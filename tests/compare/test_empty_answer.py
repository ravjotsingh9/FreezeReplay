"""An answer that is empty or not text, from the recording to the verdict."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from freezereplay.cli import main as freezereplay_main
from freezereplay.freeze import write_frozen_run
from tests.helpers import POLICY, ScriptedLLM, ask, gate, record, simple_agent

MAIL = "jane.doe" + "@" + "corp.example"
AGENT = """
from tests.helpers import Run

def run_agent(task):
    run = Run()
    with run.step("invoke_agent test") as span:
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        run.loop()
        answer = {answer!r}
        {copy}
    return answer
"""
COPY = 'span.set_attribute("freezereplay.final_answer", __import__("json").dumps(answer))'
ANSWERS = [None, "", [], {}, 0, False, "done", "null", ["a", None], ("a", 1), {"ok": True, "items": [], "note": None}]


@pytest.fixture(autouse=True)
def _no_bytecode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two agents of the same length, written in the same second, would share one bytecode file."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)


def _record(tmp_path: Path, answer: Any, copy: str = "pass") -> tuple[Path, Path]:
    """Record the agent offline, and return its run file and its frozen file."""
    frozen = record(simple_agent, ScriptedLLM(ask(text="done")), lambda call: None, tmp_path)
    frozen["trace"]["roots"][0]["attributes"] = {"gen_ai.operation.name": "invoke_agent"}
    first = tmp_path / "first.json"
    first.write_text(json.dumps({**frozen, "final_answer": answer}), encoding="utf-8")
    # The first replay is a run of the real agent, so its file is what a live run would write.
    run = tmp_path / "agent" / "replay.json"
    gate(first, tmp_path / "agent", "--replay-only", agent=AGENT.format(answer=answer, copy=copy))
    live = run.rename(tmp_path / "run.json")
    return live, write_frozen_run(live, tmp_path / "frozen")


def _check(tmp_path: Path, frozen: Path, answer: Any, *extra: str, copy: str = "pass") -> int:
    return gate(frozen, tmp_path / "agent", *extra, agent=AGENT.format(answer=answer, copy=copy))


def _self_replay(tmp_path: Path, frozen: Path) -> int:
    paths = ["--frozen", str(frozen), "--out", str(tmp_path / "self.json"), "--policy", str(POLICY)]
    return freezereplay_main(["check", "--self-replay", *paths])


@pytest.mark.parametrize("answer", ANSWERS, ids=repr)
def test_unchanged_answer_passes(tmp_path: Path, answer: Any) -> None:
    run, frozen = _record(tmp_path, answer)
    assert _check(tmp_path, frozen, answer) == 0
    assert _self_replay(tmp_path, frozen) == 0
    assert _check(tmp_path, frozen, answer, "--reference", str(run)) == 0


@pytest.mark.parametrize(
    "recorded, new, shown",
    [
        (None, "", ["- null", '+ ""']),
        ("", None, ['- ""', "+ null"]),
        (None, [], ["- null", "+ []"]),
        (None, False, ["- null", "+ false"]),
        ([], {}, ["- []", "+ {}"]),
        ("", 0, ['- ""', "+ 0"]),
        ({"ok": True}, {"ok": None}, ["- true", "+ null"]),
        (0, False, ["- 0", "+ false"]),
        (False, 0, ["- false", "+ 0"]),
        (0, 0.0, ["- 0", "+ 0.0"]),
        (1, True, ["- 1", "+ true"]),
        (1, 1.0, ["- 1", "+ 1.0"]),
        ({"ok": 1}, {"ok": True}, ["- 1", "+ true"]),
    ],
    ids=repr,
)
def test_changed_answer_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], recorded: Any, new: Any, shown: list[str]
) -> None:
    run, frozen = _record(tmp_path, recorded)
    for extra in ([], ["--reference", str(run)]):
        capsys.readouterr()
        assert _check(tmp_path, frozen, new, *extra) == 1
        printed = capsys.readouterr().out
        assert "FAIL: changed_answer final_answer" in printed
        lines = [line.strip() for line in printed.splitlines()]
        assert all(line in lines for line in shown), printed


def test_recording_without_an_answer_means_no_answer(tmp_path: Path) -> None:
    _, frozen = _record(tmp_path, None)
    payload = json.loads(frozen.read_text(encoding="utf-8"))
    del payload["final_answer"]
    frozen.write_text(json.dumps(payload), encoding="utf-8")
    assert _check(tmp_path, frozen, None) == 0
    assert _self_replay(tmp_path, frozen) == 0
    assert _check(tmp_path, frozen, "") == 1


def test_object_answer_with_redacted_values(tmp_path: Path) -> None:
    """The agent also puts a copy of its answer on its span, as JSON text."""
    answer = {"to": MAIL, "password": "pw-" + "example", "sent": []}
    _, frozen = _record(tmp_path, answer, COPY)
    text = frozen.read_text(encoding="utf-8")
    assert MAIL not in text and "<redacted:email:1>" in text
    assert _check(tmp_path, frozen, answer, copy=COPY) == 0
    assert _self_replay(tmp_path, frozen) == 0
    assert _check(tmp_path, frozen, {**answer, "sent": None}) == 1
