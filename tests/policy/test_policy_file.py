"""Missing, unreadable, and malformed policy files: defaults, or a FAIL line before replay."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from freezereplay.cli import freeze_main
from freezereplay.cli import main as freezereplay_main
from freezereplay.policy import DEFAULT_POLICY, REDACT_OPTIONS, VERDICT_SCHEMA, PolicyError, load_policy
from freezereplay.record import write_run
from freezereplay.redact import RedactionError, Rules, load_rules
from tests.helpers import DEMO_DIR as EXAMPLE

BROKEN = {
    "no-colon.yaml": b"max_token_increase\n",
    "loose-item.yaml": b"- missing_span\n",
    "not-utf8.yaml": b"\xff\xfe\n",
    "bad.json": b"{",
    "list.json": b"[]",
    "schema.yaml": b"schema_version: not-a-schema\n",
    "schema.json": b'{"schema_version": "freezereplay.policy.v9"}',
    "blank-schema.yaml": b"schema_version:\n",
    "nested.yaml": b"nested:\n  a: 1\n",
    "unknown-key.yaml": b"redact_feilds:\n  - city\n",
    "unknown-key.json": b'{"max_token_increse": 0}',
    "repeated-key.yaml": b"redact_fields: [hunter2]\nredact_fields: [b]\n",
    "merge-key.yaml": b"<<: {redact_fields: [hunter2]}\n",
    "other-key.yaml": b"no: 1\n",
    "list-key.yaml": b"? [hunter2]\n: 1\n",
    "two-documents.yaml": b"max_token_increase: 0\n---\nredact_fields: [hunter2]\n",
    "anchor.yaml": b"redact_patterns:\n  - code: &hunter2 x\n",
    "alias.yaml": b"redact_patterns:\n  - code: *hunter2\n",
    "tag.yaml": b"redact_patterns:\n  - code: !hunter2 x\n",
    "object.yaml": b"max_token_increase: !!python/object/apply:os.getcwd []\n",
    "tab.yaml": b"redact_fields:\n\t- hunter2\n",
    "open-quote.yaml": b"redact_fields: ['hunter2\n",
    "control.yaml": b"redact_fields: [hunter2\x00]\n",
    "deep.yaml": b"redact_fields: " + b"[" * 5000,
    "long-number.yaml": b"max_cost_increase: 1" + b":10" * 400 + b".5\n",
}
BAD_VALUES = {
    "word.yaml": b"cost_per_1k_input_tokens: cheap\n",
    "yes.yaml": b"max_token_increase: yes\n",
    "huge.yaml": b"max_cost_increase: 0x" + b"F" * 6000 + b"\n",
    "mapping.yaml": b"allowed_changed_fields: {hunter2: x}\n",
    "date-item.yaml": b"allowed_changed_fields: [2026-01-01]\n",
    "no-item.yaml": b"allowed_changed_fields: [no]\n",
    "nan.yaml": b"max_cost_increase: .nan\n",
    "nan-text.yaml": b"max_cost_increase: nan\n",
    "infinite.yaml": b"max_cost_increase: .inf\n",
    "infinite-rate.yaml": b"cost_per_1k_input_tokens: -.inf\n",
    "infinite.json": b'{"max_cost_increase": Infinity}',
    "word-limit.yaml": b"max_token_increase: many\n",
    "number.yaml": b"allowed_changed_fields: 5\n",
    "number-item.yaml": b"allowed_changed_fields:\n  - 5\n",
    "null-item.yaml": b"allowed_changed_fields:\n  - null\n",
    "nested-item.json": b'{"allowed_changed_fields": [["openai"]]}',
}


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    """The demo agent and its frozen run in a folder with no freezereplay.yaml."""
    shutil.copytree(EXAMPLE, tmp_path / "project")
    folder = tmp_path / "project"
    (folder / "freezereplay.yaml").unlink(missing_ok=True)
    config = folder / "freezereplay.agent.yaml"
    lines = config.read_text(encoding="utf-8").splitlines()
    config.write_text("\n".join(line for line in lines if not line.startswith("policy:")) + "\n", encoding="utf-8")
    monkeypatch.chdir(folder)
    return folder


def test_check_without_a_policy_file_uses_the_defaults(project: Path, capsys) -> None:
    assert freezereplay_main(["check", "--verbose", "--out", "cand.json"]) == 0
    shown = capsys.readouterr()
    assert '"verdict": "pass"' in shown.out
    assert shown.err.count("no policy file at freezereplay.yaml, using the default policy") == 1


@pytest.mark.parametrize("name", [*BROKEN, *BAD_VALUES])
def test_check_fails_on_a_broken_policy_before_replay(project: Path, name: str, capsys) -> None:
    (project / name).write_bytes({**BROKEN, **BAD_VALUES}[name])
    assert freezereplay_main(["check", "--out", "cand.json", "--policy", name]) == 1
    shown = capsys.readouterr().out
    assert shown.startswith("FAIL: ") and name in shown and "hunter2" not in shown
    assert not (project / "cand.json").exists()


def test_check_fails_on_a_policy_that_cannot_be_opened(project: Path, capsys) -> None:
    (project / "freezereplay.yaml").mkdir()
    assert freezereplay_main(["check", "--out", "cand.json"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: cannot read policy file freezereplay.yaml")
    assert not (project / "cand.json").exists()


def test_the_other_commands_fail_on_a_broken_policy(project: Path, capsys) -> None:
    (project / "bad.json").write_text("{", encoding="utf-8")
    assert freezereplay_main(["check", "--replay-only", "--out", "cand.json", "--policy", "bad.json"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: cannot read policy file bad.json")
    assert not (project / "cand.json").exists()

    assert freeze_main(["--run", "none.json", "--out-dir", "out", "--policy", "bad.json"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: cannot read policy file bad.json")

    tree = {"schema_version": "freezereplay.run.v1", "trace": {"roots": []}}
    (project / "tree.json").write_text(json.dumps(tree), encoding="utf-8")
    compare = ["compare", "--reference", "tree.json", "--replay", "tree.json", "--policy"]
    assert freezereplay_main([*compare, "bad.json"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: cannot read policy file bad.json")
    assert freezereplay_main([*compare, "none.yaml"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: policy file not found: none.yaml")
    assert freezereplay_main([*compare, "freezereplay.yaml"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: policy file not found: freezereplay.yaml")
    with pytest.raises(SystemExit) as exc:
        freezereplay_main(compare)
    assert exc.value.code == 2
    assert "expected one argument" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [[], ["--replay-only"], ["--json"], ["--replay-only", "--json"]],
    ids=["check", "replay-only", "json", "replay-only-json"],
)
def test_check_fails_on_a_missing_named_policy_before_replay(project: Path, extra: list[str], capsys) -> None:
    assert freezereplay_main(["check", *extra, "--out", "cand.json", "--policy", "missing.yaml"]) == 1
    shown = capsys.readouterr()
    if "--json" in extra:
        verdict = json.loads(shown.out)
        assert verdict["schema_version"] == VERDICT_SCHEMA
        assert verdict["verdict"] == "fail"
        assert verdict["mode"] == "agent"
        assert verdict["agent_tested"] is False
        assert verdict["first_drift"]["kind"] == "config_error"
        assert verdict["first_drift"]["context"] == "policy file not found: missing.yaml"
        assert "FAIL: policy file not found: missing.yaml" in shown.err
    else:
        assert shown.out.startswith("FAIL: policy file not found: missing.yaml")
    assert not (project / "cand.json").exists()


@pytest.mark.parametrize(
    "extra",
    [[], ["--replay-only"], ["--json"]],
    ids=["check", "replay-only", "json"],
)
def test_check_fails_on_a_missing_policy_in_agent_config_before_replay(project: Path, extra: list[str], capsys) -> None:
    config = project / "freezereplay.agent.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "policy: missing.yaml\n", encoding="utf-8")
    assert freezereplay_main(["check", *extra, "--out", "cand.json"]) == 1
    shown = capsys.readouterr()
    expected = f"policy file not found: {(project / 'missing.yaml').resolve()}"
    if "--json" in extra:
        verdict = json.loads(shown.out)
        assert verdict["schema_version"] == VERDICT_SCHEMA
        assert verdict["verdict"] == "fail"
        assert verdict["mode"] == "agent"
        assert verdict["agent_tested"] is False
        assert verdict["first_drift"]["kind"] == "config_error"
        assert verdict["first_drift"]["context"] == expected
        assert f"FAIL: {expected}" in shown.err
    else:
        assert shown.out.startswith(f"FAIL: {expected}")
    assert not (project / "cand.json").exists()


def test_loaders_raise_when_a_missing_file_is_required(tmp_path: Path) -> None:
    missing = tmp_path / "none.yaml"
    message = f"policy file not found: {re.escape(str(missing))}"
    with pytest.raises(PolicyError, match=message):
        load_policy(missing, required=True)
    with pytest.raises(RedactionError, match=message):
        load_rules(missing, required=True)


def _run_with_customer(path: Path, customer: str) -> Path:
    span = {
        "name": "execute_tool lookup",
        "attributes": {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "lookup",
            "gen_ai.tool.call.result": json.dumps({"customer": customer}),
        },
        "attribute_encodings": {"gen_ai.tool.call.result": "json"},
        "children": [],
    }
    run = {
        "schema_version": "freezereplay.run.v1",
        "task": {"id": "freeze-policy", "prompt": "lookup"},
        "final_answer": customer,
        "trace": {"roots": [span]},
    }
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


def test_freeze_reads_policy_from_agent_config_and_allows_cli_override(project: Path, tmp_path: Path, capsys) -> None:
    run = _run_with_customer(project / "live.json", "C-123456")
    (project / "conf").mkdir()
    (project / "conf" / "rules.yaml").write_text("redact_patterns:\n  - customer: C-\\d{6}\n", encoding="utf-8")
    config = project / "freezereplay.agent.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "policy: conf/rules.yaml\n", encoding="utf-8")

    # Picks up policy from cwd freezereplay.agent.yaml.
    assert freeze_main(["--run", str(run), "--out-dir", "out-cwd"]) == 0
    capsys.readouterr()
    text = (project / "out-cwd" / "freeze-policy.json").read_text(encoding="utf-8")
    assert "C-123456" not in text and "<redacted:customer:1>" in text

    # Picks up policy relative to --agent-config.
    other = tmp_path / "other"
    other.mkdir()
    (other / "other-rules.yaml").write_text("redact_patterns:\n  - acct: C-\\d{6}\n", encoding="utf-8")
    other_config = other / "freezereplay.agent.yaml"
    other_config.write_text(
        "schema_version: freezereplay.agent.v1\n"
        "task_id: freeze-policy\n"
        "entry_point: agent.py\n"
        "callable: run_agent\n"
        "policy: other-rules.yaml\n",
        encoding="utf-8",
    )
    assert freeze_main(["--run", str(run), "--out-dir", "out-agent", "--agent-config", str(other_config)]) == 0
    capsys.readouterr()
    text = (project / "out-agent" / "freeze-policy.json").read_text(encoding="utf-8")
    assert "C-123456" not in text and "<redacted:acct:1>" in text

    # --policy overrides policy in freezereplay.agent.yaml (even when agent config points to a missing file).
    override = project / "override.yaml"
    override.write_text("redact_patterns:\n  - override: C-\\d{6}\n", encoding="utf-8")
    config.write_text(
        config.read_text(encoding="utf-8").replace("policy: conf/rules.yaml", "policy: missing.yaml"),
        encoding="utf-8",
    )
    assert freeze_main(["--run", str(run), "--out-dir", "out-override", "--policy", str(override)]) == 0
    capsys.readouterr()
    text = (project / "out-override" / "freeze-policy.json").read_text(encoding="utf-8")
    assert "C-123456" not in text and "<redacted:override:1>" in text

    # --policy overrides a valid --agent-config whose policy is missing.
    other_config.write_text(
        other_config.read_text(encoding="utf-8").replace("other-rules.yaml", "missing.yaml"),
        encoding="utf-8",
    )
    assert (
        freeze_main(
            [
                "--run",
                str(run),
                "--out-dir",
                "out-both",
                "--agent-config",
                str(other_config),
                "--policy",
                str(override),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert "<redacted:override:1>" in (project / "out-both" / "freeze-policy.json").read_text(encoding="utf-8")


def test_freeze_fails_cleanly_on_missing_policy_or_agent_config(project: Path, tmp_path: Path, capsys) -> None:
    run = _run_with_customer(project / "live.json", "C-123456")

    # Missing explicit --policy writes nothing.
    assert freeze_main(["--run", str(run), "--out-dir", "out-1", "--policy", "missing.yaml"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: policy file not found: missing.yaml")
    assert not (project / "out-1").exists()

    # Missing explicit --agent-config writes nothing (with and without --policy).
    assert freeze_main(["--run", str(run), "--out-dir", "out-2", "--agent-config", "missing-agent.yaml"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: agent config not found: missing-agent.yaml")
    assert not (project / "out-2").exists()

    override = project / "override.yaml"
    override.write_text("allowed_changed_fields: []\n", encoding="utf-8")
    assert (
        freeze_main(
            [
                "--run",
                str(run),
                "--out-dir",
                "out-3",
                "--agent-config",
                "missing-agent.yaml",
                "--policy",
                str(override),
            ]
        )
        == 1
    )
    assert capsys.readouterr().out.startswith("FAIL: agent config not found: missing-agent.yaml")
    assert not (project / "out-3").exists()

    # Missing policy in cwd freezereplay.agent.yaml writes nothing.
    config = project / "freezereplay.agent.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "policy: missing.yaml\n", encoding="utf-8")
    assert freeze_main(["--run", str(run), "--out-dir", "out-4"]) == 1
    expected = f"FAIL: policy file not found: {(project / 'missing.yaml').resolve()}"
    assert capsys.readouterr().out.startswith(expected)
    assert not (project / "out-4").exists()

    # Missing policy in --agent-config writes nothing.
    other = tmp_path / "other"
    other.mkdir()
    other_config = other / "freezereplay.agent.yaml"
    other_config.write_text(
        "schema_version: freezereplay.agent.v1\n"
        "task_id: freeze-policy\n"
        "entry_point: agent.py\n"
        "callable: run_agent\n"
        "policy: missing-other.yaml\n",
        encoding="utf-8",
    )
    assert freeze_main(["--run", str(run), "--out-dir", "out-5", "--agent-config", str(other_config)]) == 1
    expected_other = f"FAIL: policy file not found: {(other / 'missing-other.yaml').resolve()}"
    assert capsys.readouterr().out.startswith(expected_other)
    assert not (project / "out-5").exists()


def test_freeze_uses_defaults_when_agent_config_has_no_policy(project: Path) -> None:
    run = _run_with_customer(project / "live.json", "C-123456")
    assert freeze_main(["--run", str(run), "--out-dir", "out-default"]) == 0
    assert (project / "out-default" / "freeze-policy.json").exists()


def test_both_loaders_use_defaults_for_a_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "none.yaml"
    policy = load_policy(missing)
    assert policy == DEFAULT_POLICY and policy is not DEFAULT_POLICY
    assert not load_rules(missing).off


def test_a_number_left_blank_is_unset(tmp_path: Path) -> None:
    policy = tmp_path / "freezereplay.yaml"
    policy.write_text("max_token_increase:\ncost_per_1k_input_tokens: 0.5\n", encoding="utf-8")
    loaded = load_policy(policy)
    assert loaded["max_token_increase"] is None and loaded["cost_per_1k_input_tokens"] == 0.5


@pytest.mark.parametrize("name", BROKEN)
def test_both_loaders_give_the_same_error_for_a_broken_file(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(BROKEN[name])
    with pytest.raises(PolicyError) as policy_error:
        load_policy(path)
    with pytest.raises(RedactionError) as rules_error:
        load_rules(path)
    assert str(rules_error.value) == str(policy_error.value)


@pytest.mark.parametrize(
    "stamp", ["", "schema_version: freezereplay.policy.v1\n", 'schema_version: "freezereplay.policy.v1"\n']
)
def test_a_policy_with_the_right_schema_or_none_loads(tmp_path: Path, stamp: str) -> None:
    path = tmp_path / "freezereplay.yaml"
    path.write_text(f"{stamp}max_token_increase: 2\nredact_off:\n  - email\n", encoding="utf-8")
    policy = load_policy(path)
    assert policy["schema_version"] == "freezereplay.policy.v1" and policy["max_token_increase"] == 2
    assert "email" in load_rules(path).off


def test_the_schema_error_names_the_expected_schema(tmp_path: Path) -> None:
    path = tmp_path / "freezereplay.yaml"
    path.write_text("schema_version: not-a-schema\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="must be freezereplay.policy.v1, or left out to use it, got 'not-a-schema'"):
        load_policy(path)


def test_a_yaml_error_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "freezereplay.yaml"
    path.write_text("# options\nmax_token_increase: 0\nredact_fields: a: hunter2\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="invalid YAML on line 3: mapping values are not allowed here$"):
        load_policy(path)


def test_every_command_names_an_unknown_key_and_writes_nothing(project: Path, capsys) -> None:
    (project / "freezereplay.yaml").write_text("redact_feilds:\n  - city\nmax_token_increse: 0\n", encoding="utf-8")
    message = "policy file freezereplay.yaml: unknown key redact_feilds, max_token_increse."
    tree = {"schema_version": "freezereplay.run.v1", "trace": {"roots": []}}
    (project / "tree.json").write_text(json.dumps(tree), encoding="utf-8")
    before = sorted(project.rglob("*.json"))
    for command in (
        ["check", "--out", "cand.json"],
        ["check", "--replay-only", "--out", "cand.json"],
        ["freeze", "--run", "tree.json", "--out-dir", "out"],
        ["compare", "--reference", "tree.json", "--replay", "tree.json", "--policy", "freezereplay.yaml"],
    ):
        assert freezereplay_main(command) == 1
        assert capsys.readouterr().out.startswith(f"FAIL: {message}")
    with pytest.raises(RedactionError, match=message):
        write_run([], {"id": "t"}, "", "live.json")
    assert sorted(project.rglob("*.json")) == before


def test_every_documented_key_loads(tmp_path: Path) -> None:
    options = {
        **DEFAULT_POLICY,
        "max_token_increase": 5,
        "max_cost_increase": 0.5,
        "redact_fields": ["city"],
        "redact_patterns": ["customer-number: C-[0-9]+"],
        "redact_off": ["email", "jwt"],
        "redact_allow_credentials": ["jwt"],
        "changing_values": ["date", "run-id: run-[0-9]+"],
    }
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(options), encoding="utf-8")
    assert load_policy(path) == options
    rules = load_rules(path)
    assert rules.off == ["email", "jwt"] and rules.allowed == ["jwt"]
    assert rules.is_secret_name("city") and rules.number_rule("C-1") == "customer-number"


def _load(tmp_path: Path, text: str) -> tuple[dict, Rules]:
    path = tmp_path / "freezereplay.yaml"
    path.write_text(text, encoding="utf-8")
    rules = load_rules(path)
    return load_policy(path), rules


@pytest.mark.parametrize("text", ["{}: [a.b, c.d]\n", "{}:\n- a.b\n- c.d\n", "{}:\n  - 'a.b'  # one\n  - \"c.d\"\n"])
def test_every_list_style_reads_the_same(tmp_path: Path, text: str) -> None:
    assert _load(tmp_path, text.format("allowed_changed_fields"))[0]["allowed_changed_fields"] == ["a.b", "c.d"]
    rules = _load(tmp_path, text.format("redact_fields"))[1]
    assert rules.is_secret_name("a.b") and rules.is_secret_name("c.d")


@pytest.mark.parametrize(
    "text", ["", "# only a comment\n", "---\n# only a comment\n", "\ufeffallowed_changed_fields: []\n"]
)
def test_a_file_that_sets_nothing_new_gives_the_defaults(tmp_path: Path, text: str) -> None:
    assert _load(tmp_path, text)[0] == DEFAULT_POLICY


def test_a_list_left_blank_is_empty(tmp_path: Path) -> None:
    policy, rules = _load(tmp_path, "allowed_changed_fields:\nredact_fields:\nredact_off: null\nredact_patterns: []\n")
    assert policy["allowed_changed_fields"] == [] and rules.off == []


@pytest.mark.parametrize(
    "text",
    ["1842", "0x1F", "010", "1_000", "2026-01-01", "2026-99-99", "1:30", "1.50", "null", "~", "yes", "off", "=", "C#1"],
)
def test_a_pattern_or_name_keeps_its_exact_text(tmp_path: Path, text: str) -> None:
    rules = _load(tmp_path, f"redact_patterns:\n  - code: {text}  # why\n  - {{flow: {text}}}\n")[1]
    assert [(rule.name, rule.pattern.pattern) for rule in rules._project] == [("code", text), ("flow", text)]
    if any(char.isalnum() for char in text):
        assert _load(tmp_path, f"redact_fields: [{text}]\n")[1].is_secret_name(text)


def test_quotes_keep_the_special_characters_of_a_pattern(tmp_path: Path) -> None:
    lines = ["redact_patterns:", "  - one: '[a]: #\\d'", "  - 'two: &x'", '  - three: "\\\\bx"', "  - four: ' x '"]
    rules = _load(tmp_path, "\n".join(lines))[1]
    assert [rule.pattern.pattern for rule in rules._project] == ["[a]: #\\d", "&x", "\\bx", " x "]


@pytest.mark.parametrize("item", ["code: [0-9]", 'code: "\\bx"', "code:", "{a: x, b: y}", "code: {a: x}", "[a]", "{}"])
def test_a_pattern_that_yaml_would_change_is_an_error(tmp_path: Path, item: str) -> None:
    with pytest.raises(RedactionError, match="freezereplay.yaml: .*redact_patterns.*"):
        _load(tmp_path, f"redact_patterns:\n  - {item}\n")


@pytest.mark.parametrize(
    "text",
    [
        "redact_fields:\n  - city\n    - street\n",
        "redact_fields:\n  - 'x\n  - y'\n",
        "redact_fields: [city\n  street]\n",
        "redact_patterns:\n  - a: 'x\n  - b: y'\n",
        "redact_patterns:\n  - a: x\n     - y\n",
        "redact_patterns:\n  - a: |\n     x\n",
        "allowed_changed_fields:\n  - 'x\nredact_fields:\n  - city'\n",
        "allowed_changed_fields:\n  - a\n    - b\n",
    ],
)
def test_a_value_cannot_swallow_the_next_lines(tmp_path: Path, text: str) -> None:
    line = next(number for number, row in enumerate(text.splitlines(), 1) if any(c in row for c in ("- ", "[")))
    with pytest.raises(RedactionError, match=f"invalid YAML on line {line}: a value must stay on one line"):
        _load(tmp_path, text)


@pytest.mark.parametrize("name", ["redact_fields", "redact_off", "redact_allow_credentials"])
def test_only_patterns_can_be_a_mapping(tmp_path: Path, name: str) -> None:
    with pytest.raises(RedactionError, match=f"{name} must be one value, or a flat list"):
        _load(tmp_path, f"{name}:\n  - email: x\n")


NESTED = [
    '{{"{0}": {{"redact_fields": ["city"]}}}}',
    '{{"{0}": ["x", {{"redact_fields": ["city"]}}]}}',
    '{{"{0}": ["x", ["redact_fields"]]}}',
    "{0}:\n  redact_fields:\n    - city\n",
    "{0}:\n  - x\n  - redact_fields:\n      - city\n",
    "{0}:\n  - x\n  - - city\n",
]


@pytest.mark.parametrize("text", NESTED)
@pytest.mark.parametrize("key", [*DEFAULT_POLICY, *REDACT_OPTIONS, "changing_values"])
def test_a_nested_value_is_an_error_and_not_dropped(tmp_path: Path, key: str, text: str) -> None:
    path = tmp_path / ("policy.json" if text.startswith("{{") else "policy.yaml")
    path.write_text(text.format(key), encoding="utf-8")
    message = f"policy file {re.escape(str(path))}: {key} must be one value, or a flat list"
    with pytest.raises(RedactionError, match=message):
        load_rules(path)
    with pytest.raises(PolicyError, match=message):
        load_policy(path)


@pytest.mark.parametrize("item", [{"code": ["x"]}, {"code": {"a": "x"}}, {"code": 5}, {"a": "x", "b": "y"}, {}])
def test_a_json_pattern_must_be_one_name_and_one_text(tmp_path: Path, item: dict) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"redact_patterns": [{"code": "x"}]}), encoding="utf-8")
    assert load_rules(path).number_rule("x") == "code"
    path.write_text(json.dumps({"redact_patterns": [item]}), encoding="utf-8")
    with pytest.raises(RedactionError, match="redact_patterns"):
        load_rules(path)


@pytest.mark.parametrize(
    "text",
    ["max_token_increase:\n  redact_fields:\n    - city\n", "allowed_changed_fields: [x, redact_fields: [city]]\n"],
)
def test_nothing_is_written_when_a_rule_is_nested(project: Path, text: str, capsys) -> None:
    run = write_run([], {"id": "t"}, "", "live.json")
    (project / "freezereplay.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(RedactionError, match="must be one value, or a flat list"):
        write_run([], {"id": "t"}, "", "other.json")
    assert freeze_main(["--run", str(run), "--out-dir", "out"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: policy file freezereplay.yaml: ")
    assert not (project / "other.json").exists() and not (project / "out").exists()


def test_a_json_policy_with_every_empty_form_loads(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    keys = [key for key in (*DEFAULT_POLICY, *REDACT_OPTIONS, "changing_values") if key != "schema_version"]
    for empty in (None, []):
        path.write_text(json.dumps(dict.fromkeys(keys, empty)), encoding="utf-8")
        assert load_policy(path)["max_token_increase"] is None and load_rules(path).off == []


def test_a_json_policy_that_is_nested_too_deeply_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text('{"allowed_changed_fields": ' + "[" * 200_000, encoding="utf-8")
    with pytest.raises(RedactionError, match="policy.json: it is nested too deeply"):
        load_rules(path)
