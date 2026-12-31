"""Credentials and email addresses stay out of files and reports, and replay still works."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from freezereplay.cli import freeze_main
from freezereplay.freeze import load_recording, write_frozen_run
from freezereplay.policy import load_policy
from freezereplay.record import SCHEMA_VERSION, attr_value, attribute_encodings
from freezereplay.redact import CREDENTIALS, RedactionError, Redactor, Rules, load_rules, write_checked
from freezereplay.replay import FrozenRunMiss
from tests.helpers import DEMO_FROZEN, Run, ScriptedLLM, ask, call, check, gate, record

# Joined at run time, so that no scanner takes this file for a leak. None of them is real.
FAKE = {
    "private-key": "-----BEGIN RSA PRIVATE " + "KEY-----\nabc\ndef\n-----END RSA PRIVATE " + "KEY-----",
    "url-password": "postgres://admin:" + "hunter2hunter2" + "@db.internal/main",
    "bearer-token": "Bearer " + "q8Zk" * 8,
    "jwt": ".".join(["eyJ" + "hbGciOiJI", "eyJ" + "zdWIiOiIx", "c2lnbmF0dXJl"]),
    "aws-access-key": "AKIA" + "ABCDEFGH" * 2,
    "github-token": "ghp_" + "a1B2" * 9,
    "gitlab-token": "glpat-" + "a1B2" * 5,
    "llm-api-key": "sk-" + "ant-" + "a1B2" * 8,
    "stripe-key": "sk_" + "live_" + "a1B2" * 6,
    "google-api-key": "AIza" + "a1B2c" * 7,
    "slack-token": "xoxb-" + "123456789012-abc",
    "sendgrid-key": "SG" + "." + "a1B2c3D4e5F" * 2 + "." + "a1B2" * 10 + "c3D",
    "digitalocean-token": "dop" + "_v1_" + "a1b2" * 16,
    "perplexity-key": "pplx" + "-" + "a1B2" * 12,
    "huggingface-token": "hf_" + "a1B2" * 9,
    "package-token": "npm_" + "a1B2" * 9,
}
KEY = FAKE["llm-api-key"]
MAIL = "ana@example.com"


def _value(name: str) -> str:
    """The part that has to disappear."""
    return {"url-password": "hunter2hunter2", "bearer-token": "q8Zk" * 8}.get(name, FAKE[name])


def _rules(**options: list[str]) -> Rules:
    return Rules({f"redact_{name}": value for name, value in options.items()})


# Rules


@pytest.mark.parametrize("name", CREDENTIALS)
@pytest.mark.parametrize("wrap", ["{}", "use {} now", "line\n{}\nline", "({})", "key={},"])
def test_each_credential_is_removed(name: str, wrap: str) -> None:
    text = wrap.format(FAKE[name])
    for form in (text, json.dumps({"log": text}), json.dumps({"log": json.dumps({"log": text})})):
        redacted = Redactor(Rules()).text(form)
        assert json.dumps(_value(name))[1:-1] not in redacted and _value(name) not in redacted
        assert "<redacted:" in redacted


@pytest.mark.parametrize(
    "value",
    [
        {"password": "p w"},
        {"db_password": "x"},
        {"OPENAI_API_KEY": "abc"},
        {"headers": {"Authorization": "Basic abc", "Set-Cookie": "sid=abc; path=/"}},
        {"clientSecret": ["abc", {"old": "abc"}]},
        {"token": 4711},
    ],
)
def test_secret_fields_are_removed(value: dict[str, Any]) -> None:
    redacted = json.dumps(Redactor(Rules()).value(value))
    assert "<redacted:secret-field:1>" in redacted
    assert not any(secret in redacted for secret in ("p w", '"x"', "abc", "4711"))


@pytest.mark.parametrize(
    "text, secret",
    [
        ('{"password": "p w,x"}', "p w,x"),
        ('{"password": "a\\"b"}', "b"),
        ('{"arguments": "{\\"password\\": \\"p w\\"}"}', "p w"),
        ("password=hunter22 user=ana", "hunter22"),
        ("Authorization: Bearer short1", "short1"),
        ("Cookie: a=first; b=second", "second"),
    ],
)
def test_secret_fields_inside_text(text: str, secret: str) -> None:
    redacted = Redactor(Rules()).text(text)
    assert secret not in redacted.replace("arguments", "").replace("b=", "")
    if text.startswith("{"):
        json.loads(redacted)


@pytest.mark.parametrize(
    "value",
    [
        {"next_token": "abc", "max_tokens": 5, "input_tokens": 9, "tokens": ["a"]},
        {"password": None, "has_password": True, "secret": ""},
        "Never share a password. Secrets stay secret.",
        "order 1842, 3b241101-e2bb-4255-8caf-4136c566a962, 2026-12-23T10:00:00Z, react@18.2.0",
    ],
)
def test_ordinary_values_stay(value: Any) -> None:
    assert Redactor(Rules()).value(value) == value


def test_the_same_value_gets_the_same_number() -> None:
    redacted = Redactor(Rules()).value([MAIL, f"write to {MAIL} or bo@example.com", {MAIL: 1}])
    first, second = "<redacted:email:1>", "<redacted:email:2>"
    assert redacted == [first, f"write to {first} or {second}", {first: 1}]


def test_redacting_again_changes_nothing() -> None:
    parts = [
        *FAKE.values(),
        MAIL,
        "password=",
        '"token": "',
        '"',
        "\\n",
        "\n",
        " ",
        ": ",
        "=",
        "Bearer ",
        "Cookie: ",
        "é",
        "{",
        "}",
    ]
    rng = random.Random(7)
    for _ in range(4000):
        text = "".join(rng.choice(parts) for _ in range(rng.randint(1, 9)))
        redactor = Redactor(Rules())
        once = redactor.text(text)
        assert redactor.text(once) == once
        assert Redactor(Rules()).matches(once, text), text


def test_long_text_is_quick() -> None:
    import time

    # CPU time, so a busy machine does not count. This takes about a second, and a pattern that
    # rescans the text from every position takes more than a minute.
    start = time.process_time()
    for text in ("a" * 300_000, "a@" * 100_000, "password" * 40_000, '"' * 200_000, "\\" * 200_000, "://" * 70_000):
        Redactor(Rules()).text(text)
    assert time.process_time() - start < 30


# Project rules


def test_project_rules_from_the_policy_file(tmp_path: Path) -> None:
    policy = tmp_path / "freezereplay.yaml"
    policy.write_text(
        "max_token_increase: 0  # a comment\nredact_fields:\n  - home address\nredact_patterns:\n"
        "  - customer-number: C#\\d{4}\n  - account: '\\b77\\d{4}\\b'\nredact_off:\n  - email\n",
        encoding="utf-8",
    )
    redactor = Redactor(load_rules(policy))
    value = {"home_address": "1 Main St", "note": f"C#1234 {MAIL}", "id": 771234, "count": 3}
    assert redactor.value(value) == {
        "home_address": "<redacted:secret-field:1>",
        "note": f"<redacted:customer-number:1> {MAIL}",
        "id": "<redacted:account:1>",
        "count": 3,
    }
    assert load_policy(policy)["max_token_increase"] == 0


@pytest.mark.parametrize(
    "options",
    [
        {"off": ["emial"]},
        {"off": "email"},
        {"patterns": ["no-pattern"]},
        {"patterns": ["broken: ("]},
        {"patterns": ["empty: x*"]},
        {"patterns": ["email: x"]},
        {"allow_credentials": ["email"]},
    ],
)
def test_a_wrong_rule_is_an_error(options: dict[str, Any]) -> None:
    with pytest.raises(RedactionError):
        _rules(**options)


# Record, freeze, and replay


def _agent(mail: str = MAIL, key: str = KEY, answer: str = "Sent to {mail}."):
    def agent(run: Run) -> str:
        run.messages.insert(0, {"role": "system", "content": f"You write for {mail}.\nBe brief."})
        for request in run.chat()["tool_calls"]:
            run.tool({**request, "arguments": {"to": mail, "api_key": key, "note": "hi"}})
        run.chat()
        return answer.format(mail=mail)

    return agent


@pytest.fixture
def recording(tmp_path: Path) -> dict[str, Any]:
    llm = ScriptedLLM(ask(call("send", to="?")), ask(text=f"Done, {MAIL}"))
    return record(_agent(), llm, lambda _: {"log": f"used {KEY}", "from": "bo@example.com"}, tmp_path)


def test_no_file_holds_the_values_and_the_agent_passes(recording, tmp_path: Path) -> None:
    assert check(_agent(), recording, tmp_path)["verdict"] == "pass"
    for text in (json.dumps(recording), *(path.read_text() for path in tmp_path.glob("*.json"))):
        assert MAIL not in text and KEY not in text and "bo@example.com" not in text


def test_a_changed_line_next_to_a_redacted_value(recording, tmp_path: Path) -> None:
    def changed(run: Run) -> str:
        run.messages.insert(0, {"role": "system", "content": f"You write for {MAIL}.\nBe bold."})
        return str(run.chat())

    with pytest.raises(FrozenRunMiss) as caught:
        check(changed, recording, tmp_path)
    [field] = caught.value.details["fields"]
    assert (field["recorded"], field["new"]) == ("Be brief.", "Be bold.")


def test_a_value_must_stay_linked(recording, tmp_path: Path) -> None:
    def switches(run: Run) -> str:
        run.messages.insert(0, {"role": "system", "content": f"You write for {MAIL}.\nBe brief."})
        for request in run.chat()["tool_calls"]:
            run.tool({**request, "arguments": {"to": "eve@example.com", "api_key": KEY, "note": "hi"}})
        return ""

    with pytest.raises(FrozenRunMiss) as caught:
        check(switches, recording, tmp_path)
    assert "arguments.to" in caught.value.report()
    assert "eve@" not in caught.value.report() and MAIL not in caught.value.report()


def test_a_value_only_in_the_answer(tmp_path: Path) -> None:
    def agent(answer: str):
        return lambda run: (run.chat(), answer)[1]

    frozen = record(agent(f"Ask {MAIL}"), ScriptedLLM(ask(text="ok")), None, tmp_path)
    assert frozen["final_answer"] == "Ask <redacted:email:1>"
    assert check(agent(f"Ask {MAIL}"), frozen, tmp_path)["verdict"] == "pass"
    assert check(agent("Ask nobody"), frozen, tmp_path)["verdict"] == "fail"


def test_settle_aligns_outside_request_placeholder() -> None:
    redactor = Redactor(Rules())
    recorded = {"final_answer": "Ask <redacted:email:1>"}
    replayed = {"final_answer": "Ask <redacted:email:2>"}
    assert redactor.settle(recorded, replayed) == recorded
    assert redactor.settle(recorded, replayed, frozenset({"<redacted:email:1>"})) == replayed


def test_a_rule_added_after_the_recording(recording, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("freezereplay.yaml").write_text("redact_patterns:\n  - greeting: \\bhi\\b\n", encoding="utf-8")
    assert check(_agent(), recording, tmp_path)["verdict"] == "pass"


def _agent_with_settings(stop: list[str], mail: str = MAIL):
    def agent(run: Run) -> str:
        with run.step("settings") as span:
            span.set_attribute("gen_ai.request.stop_sequences", stop)
            span.set_attribute("gen_ai.request.max_tokens", 1024)
            span.set_attribute("gen_ai.request.temperature", 0.5)
            run.messages.insert(0, {"role": "system", "content": f"You write for {mail}."})
            return run.chat()["content"]

    return agent


def _settings(recording: dict[str, Any]) -> dict[str, Any]:
    return recording["trace"]["roots"][0]["children"][0]["attributes"]


def test_request_settings_that_are_not_text(tmp_path: Path, monkeypatch) -> None:
    """Lists are redacted. Numbers stay, even where a project's pattern matches them."""
    monkeypatch.chdir(tmp_path)
    Path("freezereplay.yaml").write_text("redact_patterns:\n  - pin: \\b\\d{4}\\b\n", encoding="utf-8")
    agent = _agent_with_settings(["END", f"From: {MAIL}", KEY, "bo@example.com"])
    frozen = record(agent, ScriptedLLM(ask(text="ok")), None, tmp_path)
    assert _settings(frozen) == {
        "gen_ai.request.stop_sequences": [
            "END", "From: <redacted:email:1>", "<redacted:llm-api-key:1>", "<redacted:email:2>"
        ],
        "gen_ai.request.max_tokens": 1024,
        "gen_ai.request.temperature": 0.5,
    }  # fmt: skip
    assert f"for {_settings(frozen)['gen_ai.request.stop_sequences'][1][6:]}." in json.dumps(frozen["llm_calls"])
    assert check(agent, frozen, tmp_path)["verdict"] == "pass"
    changed = _agent_with_settings(["STOP", f"From: {MAIL}", KEY, "bo@example.com"])
    assert check(changed, frozen, tmp_path)["verdict"] == "fail"


def test_a_secret_request_setting_is_removed_whatever_its_type() -> None:
    span = {"name": "chat", "attributes": {"gen_ai.request.api_key": 12345678, "gen_ai.request.password": ["hunter2"]}}
    [root] = Redactor(Rules()).redact_run({"trace": {"roots": [span]}})["trace"]["roots"]
    assert list(root["attributes"].values()) == ["<redacted:secret-field:1>", ["<redacted:secret-field:2>"]]


def test_the_last_search_covers_request_settings_that_are_not_text(tmp_path: Path) -> None:
    def write(**settings: Any) -> None:
        attributes = {f"gen_ai.request.{name}": value for name, value in settings.items()}
        payload = {"trace": {"roots": [{"name": "chat", "attributes": attributes}]}}
        write_checked(tmp_path / "x.json", payload, Rules())

    write(max_tokens=1024, stream=True, stop_sequences=["END"])
    for settings in ({"stop_sequences": [MAIL]}, {"api_key": 12345678}, {"password": ["hunter2"]}):
        with pytest.raises(RedactionError):
            write(**settings)


def test_the_gate_shows_no_secret(tmp_path: Path, capsys) -> None:
    agent = "from refund_agent import run_agent as run_demo\n\ndef run_agent(task):\n"
    agent += "    run_demo(task)\n    return 'mail {} with {}'\n"
    assert gate(DEMO_FROZEN, tmp_path, agent=agent.format(MAIL, KEY)) == 1
    shown = capsys.readouterr().out
    assert "changed_answer" in shown and "<redacted:email:1>" in shown
    assert MAIL not in shown and KEY not in shown


# The last search


def _raw_run(path: Path, text: str) -> Path:
    attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "read"}
    attributes["gen_ai.tool.call.result"] = attr_value({"log": text})
    span = {"name": "execute_tool read", "attributes": attributes, "children": []}
    span["attribute_encodings"] = attribute_encodings(attributes)
    run = {
        "schema_version": SCHEMA_VERSION,
        "task": {"id": "t", "prompt": ""},
        "final_answer": "",
        "trace": {"roots": [span]},
    }
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


@pytest.mark.parametrize("text", [KEY, f"line\n{KEY}"])
def test_a_credential_that_is_left_stops_the_file(tmp_path: Path, text: str, capsys) -> None:
    run = _raw_run(tmp_path / "run.json", text)
    policy = tmp_path / "freezereplay.yaml"
    policy.write_text("redact_off:\n  - llm-api-key\n", encoding="utf-8")
    assert freeze_main(["--run", str(run), "--out-dir", str(tmp_path / "out"), "--policy", str(policy)]) == 1
    shown = capsys.readouterr().out
    assert "llm-api-key in tool_calls[0].result.log" in shown and KEY not in shown
    assert not (tmp_path / "out").exists()

    policy.write_text(policy.read_text() + "redact_allow_credentials:\n  - llm-api-key\n", encoding="utf-8")
    assert freeze_main(["--run", str(run), "--out-dir", str(tmp_path / "out"), "--policy", str(policy)]) == 0
    assert "turned off: llm-api-key" in capsys.readouterr().err


def test_the_error_hides_a_credential_in_a_field_name(tmp_path: Path) -> None:
    with pytest.raises(RedactionError) as caught:
        write_checked(tmp_path / "x.json", {"a": {KEY: KEY}}, Rules())
    assert KEY not in str(caught.value) and not (tmp_path / "x.json").exists()


def test_freezing_an_old_run_redacts_it(tmp_path: Path) -> None:
    path = write_frozen_run(_raw_run(tmp_path / "run.json", f"{KEY} {MAIL}"), tmp_path / "out")
    assert KEY not in path.read_text() and MAIL not in path.read_text()


@pytest.mark.parametrize(
    "payload, options, where",
    [
        ({"a": {"password": "hunter2-x"}}, {}, "secret-field in a.password"),
        ({"token": 4711}, {}, "secret-field in token"),
        ({"clientSecret": [{"hunter2-x": "abc"}]}, {}, "secret-field in clientSecret"),
        ({"password": f"hunter2-x {'<redacted:email:1>'}"}, {}, "secret-field in password"),
        ({"log": "password=hunter2-x"}, {}, "secret-field in log"),
        ({"log": json.dumps({"token": 4711})}, {}, "secret-field in log.token"),
        ({"log": json.dumps({"log": json.dumps({"password": ["hunter2-x"]})})}, {}, "secret-field in log.log.password"),
        ({"password=hunter2-x": 1}, {}, "secret-field in (a field name)"),
        (
            {"home_address": "hunter2-x"},
            {"fields": ["home address"], "off": ["secret-field"]},
            "secret-field in home_address",
        ),
        ({"home_address=hunter2-x": MAIL}, {"fields": ["home address"]}, "email in (a hidden name)"),
        ({json.dumps({"token": 4711}): MAIL}, {}, "email in (a hidden name)"),
        ({"a": [f"to {MAIL}"]}, {}, "email in a[0]"),
        ({MAIL: 1}, {}, "email in (a field name)"),
        ({"log": json.dumps({"to": MAIL})}, {}, "email in log.to"),
        ({"tool_calls": [{"result": {"usage": MAIL, "task_id": MAIL}}]}, {}, "email in tool_calls[0].result.usage"),
    ],
)
def test_a_secret_field_or_email_that_is_left_stops_the_file(tmp_path: Path, payload, options, where: str) -> None:
    with pytest.raises(RedactionError) as caught:
        write_checked(tmp_path / "x.json", payload, _rules(**options))
    shown = str(caught.value)
    assert where in shown and "redact_off" in shown
    assert not any(value in shown for value in ("hunter2", "4711", MAIL))
    assert not (tmp_path / "x.json").exists()


@pytest.mark.parametrize(
    "payload, off",
    [
        ({"password": "hunter2-x", "log": "password=hunter2-x"}, ["secret-field"]),
        ({"to": MAIL}, ["email"]),
        ({"password": "<redacted:secret-field:1>", "to": "<redacted:email:1>"}, []),
        ({"log": json.dumps({"Authorization": "Bearer <redacted:bearer-token:1>"})}, []),
        ({"password": None, "has_password": True, "secret": "", "max_tokens": 5}, []),
        ({"log": json.dumps({"password": None, "secret": "", "token": False})}, []),
    ],
)
def test_the_last_search_accepts_what_may_stay(tmp_path: Path, payload, off: list[str]) -> None:
    assert write_checked(tmp_path / "x.json", payload, _rules(off=off)).exists()


def test_the_last_search_accepts_what_redaction_keeps(tmp_path: Path) -> None:
    """The task id, usage counts, and the encoding of an attribute with a secret name."""
    attributes = {
        "freezereplay.task.id": MAIL, "gen_ai.usage.token": 7, "gen_ai.request.token": 8, "app.password": "hunter2-x",
        "app.api.key": "plain", "app.data": json.dumps({"page.token": "plain"}),
    }  # fmt: skip
    child = {"name": "inner", "attributes": attributes, "attribute_encodings": {"app.password": "text"}, "children": []}
    call = {"name": "chat", "attributes": {"gen_ai.operation.name": "chat"}, "children": []}
    root = {"name": "root", "attributes": {}, "children": [child, call]}
    run = {"schema_version": SCHEMA_VERSION, "task": {"id": MAIL}, "final_answer": "", "trace": {"roots": [root]}}
    path = write_checked(tmp_path / "run.json", Redactor(Rules()).redact_run(run), Rules())
    assert "hunter2" not in path.read_text()
    assert write_frozen_run(path, tmp_path / "out", Rules()).name == f"{MAIL}.json"

    call = {"index": 0, "model": "m", "input_messages": [], "output_messages": [], "usage": {"token": 7}}
    frozen = {"schema_version": "freezereplay.frozen.v1", "task_id": MAIL, "task": {"id": MAIL}, "llm_calls": [call]}
    write_checked(tmp_path / "frozen.json", Redactor(Rules()).redact_frozen(frozen), Rules())


JSON_TEXTS = {
    "number": '{"token":471147114711471147114711, "to": "ana@example.com"}',
    "list": '{"errors": {"password": ["must be at least 8 characters"]}}',
    "schema": '{"type": "object", "properties": {"password": {"type": "string", "minLength": 8}}}',
    "nested": json.dumps({"log": '{"cookie": {"secure": true, "sid": 471147114711471147114711}}'}),
    "escaped name": '{"page\\u002etoken": "abc", "token": 471147114711471147114711}',
}


def _sends(text: str):
    """An agent that sends JSON text of its own, and passes on what the tool returned."""

    def agent(run: Run) -> str:
        run.messages.insert(0, {"role": "system", "content": text})
        for request in run.chat()["tool_calls"]:
            run.tool({**request, "arguments": {"body": text}})
        run.chat()
        return text

    return agent


@pytest.mark.parametrize("text", JSON_TEXTS.values(), ids=JSON_TEXTS)
def test_json_text_is_recorded_frozen_and_checked(tmp_path: Path, text: str) -> None:
    llm = ScriptedLLM(ask(call("read", body="?")), ask(text="ok"))
    frozen = record(_sends(text), llm, lambda _: text, tmp_path)
    frozen_path = write_frozen_run(tmp_path / "live.json", tmp_path / "out", Rules())
    frozen_text = frozen_path.read_text()
    assert load_recording(frozen_path) == frozen and "<redacted:secret-field:1>" in frozen_text
    assert not any(
        value in frozen_text for value in ("471147114711471147114711", "at least 8", 'minLength\\": 8', MAIL)
    )
    assert check(_sends(text), frozen, tmp_path)["verdict"] == "pass"


def test_changed_json_text_is_a_miss(tmp_path: Path) -> None:
    llm = ScriptedLLM(ask(call("read", body="?")), ask(text="ok"))
    frozen = record(
        _sends('{"token": 471147114711471147114711, "again": {"token": 471147114711471147114711}, "n": 1}'),
        llm,
        lambda _: "",
        tmp_path,
    )
    for changed in (
        '{"token": 471147114711471147114711, "again": {"token": 471147114711471147114711}, "n": 2}',
        '{"token": 471147114711471147114711, "again": {"token": 471247124712471247124712}, "n": 1}',
        '{"token": 471147114711471147114711, "n": 1}',
    ):
        with pytest.raises(FrozenRunMiss) as caught:
            check(_sends(changed), frozen, tmp_path)
        assert "471" not in caught.value.report()
    # Without a redacted value, even the spacing counts.
    assert not Redactor(Rules()).matches('{"a": 1}', '{"a":1}')


def test_json_text_keeps_its_form_and_numbers() -> None:
    for text in ('{"a":1,  "b":"\\u00e9"}', '{"max_tokens":5}', "{broken", '{"password":"<redacted:secret-field:3>"}'):
        assert Redactor(Rules()).value(text) == text
    frozen = {
        "task": {"id": "t", "note": '{"token": 471147114711471147114711}'},
        "final_answer": '{"password":"<redacted:secret-field:1>"}',
    }
    redacted = Redactor(Rules()).redact_frozen(frozen)
    assert redacted["final_answer"] == frozen["final_answer"]
    assert redacted["task"]["note"] == '{"token": "<redacted:secret-field:2>"}'
    assert Redactor(Rules()).redact_frozen(redacted) == redacted


def _posts(*bodies: str):
    def agent(run: Run) -> str:
        for request, body in zip(run.chat()["tool_calls"], bodies, strict=True):
            run.tool({**request, "arguments": {"body": body}})
        return "ok"

    return agent


@pytest.mark.parametrize(
    "form",
    [
        lambda name: json.dumps({"headers": {"Authorization": [f"Bearer {name * 20}"]}}),
        lambda name: json.dumps({"errors": {"password": [f"must not contain {name}@example.com"]}}),
        lambda name: json.dumps(json.dumps({"token": [f"{name}@example.com"]})),
        lambda name: json.dumps({json.dumps({"token": [f"{name}@example.com"]}): 1}),
    ],
)
def test_a_secret_in_json_text_stays_linked(tmp_path: Path, form) -> None:
    def freeze(*bodies: str) -> dict[str, Any]:
        return record(
            _posts(*bodies), ScriptedLLM(ask(*[call("post", body="?") for _ in bodies])), lambda _: "", tmp_path
        )

    one, two = form("a"), form("b")
    assert check(_posts(one, two, one), freeze(one, two, one), tmp_path)["verdict"] == "pass"
    for recorded, changed in (((one, one), (one, two)), ((one, two), (one, one)), ((one, two, one), (one, two, two))):
        with pytest.raises(FrozenRunMiss):
            check(_posts(*changed), freeze(*recorded), tmp_path)


@pytest.mark.parametrize("result", ['{"token": 471147114711471147114711}', 'password="p 471147114711471147114711"'])
def test_a_text_result_encoded_without_attr_value(tmp_path: Path, result: str) -> None:
    """A plain ``json.dumps`` makes a JSON string that holds the text, and no encoding is known."""
    path = _raw_run(tmp_path / "raw.json", "")
    raw = json.loads(path.read_text())
    [span] = raw["trace"]["roots"]
    span["attributes"]["gen_ai.tool.call.result"] = json.dumps(result)
    del span["attribute_encodings"]
    run = write_checked(tmp_path / "run.json", Redactor(Rules()).redact_run(raw), Rules())
    assert "471147114711471147114711" not in run.read_text()
    frozen_text = json.loads(write_frozen_run(run, tmp_path / "out", Rules()).read_text())
    assert frozen_text["tool_calls"][0]["result"] == Redactor(Rules()).value(json.dumps(result))
    with pytest.raises(RedactionError):
        write_checked(tmp_path / "x.json", raw, Rules())


def test_a_recording_with_a_partly_replaced_secret(tmp_path: Path) -> None:
    body = json.dumps({"Authorization": ["Bearer " + "q8Zk" * 8]})
    frozen = record(_posts(body), ScriptedLLM(ask(call("post", body="?"))), lambda _: "", tmp_path)
    old = Redactor(Rules()).text(body)
    assert "Bearer <redacted:bearer-token:1>" in old
    frozen["tool_calls"][0]["arguments"]["body"] = old
    assert check(_posts(body), frozen, tmp_path)["verdict"] == "pass"
