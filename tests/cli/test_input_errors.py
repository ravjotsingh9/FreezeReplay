"""A bad input file ends a command with a short error, not with a traceback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from freezereplay.cli import main
from tests.helpers import DEMO_FROZEN as DEMO
from tests.helpers import gate

FILES = {
    "missing": (None, "cannot read input.json"),
    "a folder": ("folder", "cannot read input.json"),
    "not JSON": ("{bad", "input.json is not valid JSON"),
    "not UTF-8": (b"\xff\xfe", "input.json is not valid JSON"),
    "a list": ("[]", "input.json must hold a JSON object"),
    "another format": ('{"schema_version": "other.v1"}', "got 'other.v1'"),
}


@pytest.fixture(params=FILES)
def message(request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    content, expected = FILES[request.param]
    if content == "folder":
        Path("input.json").mkdir()
    elif content is not None:
        Path("input.json").write_bytes(content if isinstance(content, bytes) else content.encode())
    return expected


@pytest.mark.parametrize(
    "command",
    [
        lambda: main(["freeze", "--run", "input.json"]),
        lambda: main(["compare", "--reference", "input.json", "--replay", "input.json"]),
    ],
    ids=["freeze", "compare"],
)
def test_a_bad_file_is_a_short_error(command, message: str, capsys) -> None:
    assert command() == 1
    printed = capsys.readouterr().out
    assert printed.startswith("FAIL: ") and message in printed


@pytest.mark.parametrize("task", [[], ["--task", "refund-1842"]], ids=["no task", "task"])
@pytest.mark.parametrize(
    "command",
    [lambda argv: main(["check", *argv]), lambda argv: main(["check", "--replay-only", *argv])],
    ids=["check", "replay"],
)
def test_a_bad_recording_is_a_short_error(command, task: list[str], message: str, capsys) -> None:
    assert command(["--frozen", "input.json", "--self-replay", *task]) == 1
    failures = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL: ")]
    assert len(failures) == 1 and "input.json" in failures[0]
    assert message in failures[0] or "missing frozen run" in failures[0]


def test_a_bad_reference_is_a_short_error(message: str, tmp_path: Path, capsys) -> None:
    assert gate(DEMO, tmp_path / "agent", "--reference", "input.json") == 1
    printed = capsys.readouterr().out
    assert printed.startswith("FAIL: ") and message in printed


def test_a_run_without_a_task_is_a_short_error(tmp_path: Path, capsys) -> None:
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"schema_version": "freezereplay.run.v1"}), encoding="utf-8")
    assert main(["freeze", "--run", str(path), "--out-dir", str(tmp_path)]) == 1
    assert "FAIL: the run has no task id" in capsys.readouterr().out


def test_compare_refuses_frozen_runs(capsys) -> None:
    """Their values sit outside the tree, so changed values would look the same."""
    assert main(["compare", "--reference", str(DEMO), "--replay", str(DEMO)]) == 1
    assert "got 'freezereplay.frozen.v2'" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["compare reference", "compare replay", "check"])
def test_only_run_files_can_be_compared(command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Reject non-run files such as serialized normalized trees."""
    monkeypatch.chdir(tmp_path)
    run = {"schema_version": "freezereplay.run.v1", "trace": {"roots": []}}
    Path("run.json").write_text(json.dumps(run), encoding="utf-8")
    Path("tree.json").write_text(json.dumps({**run, "schema_version": "freezereplay.normalized.v1"}), encoding="utf-8")
    code = {
        "compare reference": lambda: main(["compare", "--reference", "tree.json", "--replay", "run.json"]),
        "compare replay": lambda: main(["compare", "--reference", "run.json", "--replay", "tree.json"]),
        "check": lambda: gate(DEMO, tmp_path / "agent", "--reference", "tree.json"),
    }[command]()
    assert code == 1
    message = "FAIL: tree.json: expected freezereplay.run.v1, got 'freezereplay.normalized.v1'\n"
    assert capsys.readouterr().out == message


def _change(document: dict, place: str, value: object) -> dict:
    *parents, last = [int(part) if part.isdigit() else part for part in place.split("/")]
    holder = document
    for part in parents:
        holder = holder[part]
    holder[last] = value
    return document


BROKEN_PARTS = [
    ("trace", "x", "trace in the file must be an object"),
    ("trace/roots", "x", "roots in trace must be a list"),
    ("trace/roots/0", 5, "trace.roots[0] must be an object"),
    ("trace/roots/0/attributes", [1], "attributes in trace.roots[0] must be an object"),
    ("trace/roots/0/children", "x", "children in trace.roots[0] must be a list"),
    ("task", "refund-1842", "task in the file must be an object"),
]


@pytest.mark.parametrize(
    "place, value, message", [*BROKEN_PARTS, ("llm_calls/0", None, "llm_calls[0] must be an object")]
)
@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
def test_a_recording_with_a_broken_part_is_a_short_error(
    place: str, value: object, message: str, extra: list[str], tmp_path: Path, capsys
) -> None:
    path = tmp_path / "input.json"
    path.write_text(json.dumps(_change(json.loads(DEMO.read_text(encoding="utf-8")), place, value)), encoding="utf-8")
    assert main(["check", "--frozen", str(path), "--self-replay", "--out", str(tmp_path / "out.json"), *extra]) == 1
    assert f"input.json is broken: {message}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "place, value",
    [
        ("trace/roots/0/children/0/call/kind", None),
        ("trace/roots/0/children/0/call/kind", "tool"),
        ("trace/roots/0/children/0/call/index", 9),
        ("trace/roots/0/children/0/call/recorded", ["other"]),
        ("trace/roots/0/call", {"kind": "llm", "index": 0}),
    ],
)
def test_a_call_that_points_nowhere_is_a_miss(place: str, value: object, tmp_path: Path, capsys) -> None:
    path = tmp_path / "input.json"
    path.write_text(json.dumps(_change(json.loads(DEMO.read_text(encoding="utf-8")), place, value)), encoding="utf-8")
    assert main(["check", "--frozen", str(path), "--self-replay", "--out", str(tmp_path / "out.json")]) == 1
    assert "FAIL: a call in the saved path does not point to" in capsys.readouterr().out
    assert main(["check", "--json", "--frozen", str(path), "--self-replay", "--out", str(tmp_path / "out.json")]) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert (verdict["first_drift"]["kind"], verdict["mode"], verdict["agent_tested"]) == (
        "recording_error",
        "self_replay",
        False,
    )


@pytest.mark.parametrize(
    "place, value, message",
    [
        *BROKEN_PARTS,
        ("trace/roots/0/attributes", {"gen_ai.usage.input_tokens": "many"}, "must be a number"),
        ("trace/roots/0/start_time_unix_nano", [], "must be a number"),
    ],
)
def test_a_run_with_a_broken_part_is_a_short_error(
    place: str, value: object, message: str, tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    run = {
        "schema_version": "freezereplay.run.v1",
        "task": {"id": "refund-1842"},
        "trace": {"roots": [{"name": "step", "attributes": {}, "children": []}]},
    }
    Path("input.json").write_text(json.dumps(_change(run, place, value)), encoding="utf-8")
    for command in (
        lambda: main(["freeze", "--run", "input.json"]),
        lambda: main(["compare", "--reference", "input.json", "--replay", "input.json"]),
        lambda: gate(DEMO, tmp_path / "agent", "--reference", "input.json"),
    ):
        assert command() == 1
        printed = capsys.readouterr().out
        assert "FAIL: input.json is broken: " in printed and message in printed


@pytest.mark.parametrize("trace", [{}, {"trace": None}, {"trace": {}}], ids=["missing", "null", "no roots"])
def test_compare_needs_a_trace(trace: dict, tmp_path: Path, capsys) -> None:
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"schema_version": "freezereplay.run.v1", **trace}), encoding="utf-8")
    assert main(["compare", "--reference", str(path), "--replay", str(path)]) == 1
    assert "input.json has no trace" in capsys.readouterr().out
