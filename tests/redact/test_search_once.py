"""A check searches each text for secrets once, however often the agent sends it."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import freezereplay
from freezereplay.freeze import write_frozen_run
from freezereplay.record import record_run, write_run
from freezereplay.redact import RedactionError, Redactor, Rules, final_check, rules, write_checked
from tests.helpers import TASK, Run, ScriptedLLM, ask, call

PROMPT = "You look at alerts, and explain what caused them."
MAIL = "ana@example.com"
STEPS = 6

Agent = Callable[[dict[str, Any]], str]


def _result(step: int) -> str:
    return f"pod-{step} was restarted after it ran out of memory"


def _live() -> Run:
    replies = [ask(call("look", step=step)) for step in range(STEPS)]
    return Run(
        ScriptedLLM(*replies, ask(text="It needs more memory.")), lambda request: _result(request["arguments"]["step"])
    )


def _replayed() -> Run:
    return Run(provider=ScriptedLLM.provider)


def _agent(make_run: Callable[[], Run], edit: Callable[[list[dict[str, Any]]], None] | None = None) -> Agent:
    """Call one tool per step. ``edit`` changes the messages in place after the first model call."""

    def run_agent(task: dict[str, Any]) -> str:
        run = make_run()
        run.messages.insert(0, {"role": "system", "content": PROMPT})
        while True:
            reply = run.chat(model="model-a")
            if not reply["tool_calls"]:
                return reply["content"]
            for request in reply["tool_calls"]:
                run.tool(request)
            if edit and request["arguments"]["step"] == 0:
                edit(run.messages)

    return run_agent


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)  # Without a policy file, so only the built-in rules apply.
    return tmp_path


def _freeze(agent: Agent, folder: Path) -> Path:
    with record_run() as exporter:
        answer = agent(TASK)
    return write_frozen_run(write_run(exporter.spans, TASK, answer, folder / "live.json"), folder)


def _count_searches(monkeypatch: pytest.MonkeyPatch) -> Counter[tuple[str, str]]:
    """Count how often each pattern searches each whole text."""
    searches: Counter[tuple[str, str]] = Counter()
    search = rules._matches

    def counted(rule: Any, text: str, start: int, end: int) -> Iterator[Any]:
        searches[rule.pattern.pattern, str(text)] += 1
        return search(rule, text, start, end)

    monkeypatch.setattr(rules, "_matches", counted)
    return searches


def test_a_check_searches_a_message_once(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frozen = _freeze(_agent(_live), folder)
    searches = _count_searches(monkeypatch)
    assert freezereplay.check(frozen, _agent(_replayed))["verdict"] == "pass"
    for text in (PROMPT, _result(0), _result(STEPS - 1)):
        counts = {count for (_, searched), count in searches.items() if searched == text}
        assert counts == {1}, f"{text!r} was searched {counts} times"


def test_the_last_search_of_a_file_looks_for_a_credential_in_a_message_once(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    searches: Counter[tuple[str, str]] = Counter()

    class Counted:
        def __init__(self, pattern: str) -> None:
            self.pattern = pattern

        def search(self, text: str) -> None:
            searches[self.pattern, text] += 1

    replay = folder / "replay.json"
    assert freezereplay.check(_freeze(_agent(_live), folder), _agent(_replayed), out=replay)["verdict"] == "pass"
    monkeypatch.setattr(final_check, "re", SimpleNamespace(compile=Counted))
    final_check.refuse_credentials(json.loads(replay.read_text(encoding="utf-8")), Rules())
    for text in (PROMPT, _result(0)):
        assert {count for (_, searched), count in searches.items() if searched == text} == {1}


def test_a_message_that_changes_after_it_was_sent_is_searched_again(folder: Path) -> None:
    def edit(messages: list[dict[str, Any]]) -> None:
        messages[0]["content"] += f" Write to {MAIL}."

    frozen = _freeze(_agent(_live, edit), folder)
    replay = folder / "replay.json"
    assert freezereplay.check(frozen, _agent(_replayed, edit), out=replay)["verdict"] == "pass"
    for path in (folder / "live.json", frozen, replay):
        text = path.read_text(encoding="utf-8")
        assert PROMPT in text and "Write to <redacted:email:1>." in text
        assert MAIL not in text


def test_a_text_that_was_searched_is_still_replaced_below_a_secret_name() -> None:
    redactor = Redactor(Rules())
    assert redactor.value(["open sesame", {"password": "open sesame"}, "open sesame"]) == [
        "open sesame",
        {"password": "<redacted:secret-field:1>"},
        "open sesame",
    ]


def test_other_rules_search_the_same_text_again() -> None:
    assert Redactor(Rules({"redact_off": ["email"]})).value(MAIL) == MAIL
    assert Redactor(Rules()).value(MAIL) == "<redacted:email:1>"


def test_what_was_found_in_a_text_cannot_be_edited() -> None:
    found = Rules()
    found.spans(MAIL).clear()
    assert [span.value for span in found.spans(MAIL)] == [MAIL]
    assert MAIL not in json.dumps(Redactor(found).value({"to": MAIL}))


@pytest.mark.parametrize("secret", [MAIL, "ghp_" + "a1B2" * 9])
def test_the_content_of_an_enum_is_searched_and_not_its_name(secret: str, tmp_path: Path) -> None:
    member = Enum("Setting", {"FIRST": secret}, type=str).FIRST
    assert [span.value for span in Rules().spans(member)] == [secret]
    with pytest.raises(RedactionError):
        write_checked(tmp_path / "file.json", {"setting": member}, Rules())
