"""A failed replay says which step failed and what changed, and it cannot be hidden."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from freezereplay.policy import VERDICT_SCHEMA
from freezereplay.replay import FrozenRunMiss
from freezereplay.report import changed_fields
from tests.helpers import DEMO_FROZEN as DEMO
from tests.helpers import Run, ScriptedLLM, ask, call, check, gate, record

PROMPT = "\n".join([f"Rule {number}: be careful." for number in range(40)])


def _agent(system: str = PROMPT, **arguments: Any):
    def agent(run: Run) -> str:
        run.messages.insert(0, {"role": "system", "content": system})
        reply = run.chat()
        for request in reply["tool_calls"]:
            run.tool({**request, "arguments": arguments or request["arguments"]})
        return run.chat()["content"]

    return agent


@pytest.fixture
def recording(tmp_path: Path) -> dict[str, Any]:
    model = ScriptedLLM(ask(call("lookup", order_id="1842", depth=1)), ask(text="done"))
    return record(_agent(), model, lambda _: {"found": True}, tmp_path)


def _miss(agent, frozen: dict[str, Any], tmp_path: Path) -> FrozenRunMiss:
    with pytest.raises(FrozenRunMiss) as caught:
        check(agent, frozen, tmp_path)
    return caught.value


def test_one_changed_prompt_line(recording, tmp_path: Path) -> None:
    miss = _miss(_agent(PROMPT.replace("Rule 7: be careful", "Rule 7: be bold")), recording, tmp_path)
    assert miss.details["step"] == "1 of 3, model call model-a"
    assert miss.details["fields"] == [
        {
            "field": "input_messages[0].content",
            "recorded": "Rule 7: be careful.",
            "new": "Rule 7: be bold.",
            "role": "system",
        }
    ]
    report = miss.report()
    assert "(system message)" in report and "- Rule 7: be careful." in report and "+ Rule 7: be bold." in report
    assert "Rule 8" not in report and "next:" in report


def test_changed_tool_argument(recording, tmp_path: Path) -> None:
    miss = _miss(_agent(order_id="9999", depth=1), recording, tmp_path)
    assert "tool call lookup" in str(miss)
    assert miss.details["fields"] == [{"field": "arguments.order_id", "recorded": "1842", "new": "9999"}]
    assert miss.details["last_matched"] == "1 of 3, model call model-a"


def test_extra_call_shows_the_call_and_the_last_match(recording, tmp_path: Path) -> None:
    def extra(run: Run) -> str:
        answer = _agent()(run)
        run.tool(call("refund", amount=5))
        return answer

    miss = _miss(extra, recording, tmp_path)
    assert "extra tool call refund" in str(miss)
    assert miss.details["last_matched"] == "3 of 3, model call model-a"
    assert "arguments" in miss.report() and "5" in miss.report()


def test_call_that_was_never_made(recording, tmp_path: Path) -> None:
    def stops(run: Run) -> str:
        run.messages.insert(0, {"role": "system", "content": PROMPT})
        run.chat()
        return "done"

    miss = _miss(stops, recording, tmp_path)
    assert "never made 2 recorded call(s), first tool call lookup" in str(miss)


def _hides_the_miss(run: Run) -> str:
    try:
        _agent()(run)
        run.tools(call("refund"))  # no span, so the path looks unchanged
    except Exception:
        pass
    return "done"


@pytest.mark.parametrize("behavior", ["swallows", "raises", "exits", "retries"])
def test_an_agent_cannot_hide_a_miss(behavior: str, tmp_path: Path, capsys) -> None:
    """Through the real gate, with an agent file that catches everything."""
    endings = {
        "swallows": "pass\n    return ANSWER",
        "raises": "raise RuntimeError('provider unavailable')\n    return ANSWER",
        "exits": "raise SystemExit(0)\n    return ANSWER",
        "retries": "return run_demo(task)\n    return ANSWER",
    }
    agent = f"""
from freezereplay.replay import active_session
from refund_agent import run_agent as run_demo
ANSWER = "Refunded order 1842: canvas tote (arrived damaged)."

def run_agent(task):
    try:
        run_demo(task)
        active_session().serve_tool("refund", {{}})
    except Exception:
        {endings[behavior]}
"""
    assert gate(DEMO, tmp_path, agent=agent) == 1
    printed = capsys.readouterr().out
    assert "FAIL: frozen-run miss: extra tool call refund" in printed
    assert not (tmp_path / "replay.json").exists()


def test_a_swallowed_miss_is_final_without_the_gate(recording, tmp_path: Path) -> None:
    assert "refund" in str(_miss(_hides_the_miss, recording, tmp_path))


def test_json_verdict_has_the_same_details(tmp_path: Path, capsys) -> None:
    agent = "import refund_agent as demo\n\ndef run_agent(task):\n"
    agent += "    return demo.run_agent({**task, 'prompt': 'Changed {prompt}'})"
    assert gate(DEMO, tmp_path, agent=agent) == 1
    verdict, end = json.JSONDecoder().raw_decode(capsys.readouterr().out)
    assert (
        verdict["schema_version"],
        verdict["verdict"],
        verdict["mode"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "fail", "agent", True)
    failure = verdict["first_drift"]
    assert failure["kind"] == "frozen_run_miss" and failure["step"] == "1 of 3, model call mock-refund"
    assert [(item["field"], item["new"]) for item in failure["fields"]] == [
        ("input_messages[1].content", "Changed {prompt}")
    ]


def test_a_failed_comparison_shows_both_values(tmp_path: Path, capsys) -> None:
    agent = "from refund_agent import run_agent as run_demo\n\ndef run_agent(task):\n"
    agent += "    return run_demo(task) + ' Bye.'"
    assert gate(DEMO, tmp_path, agent=agent) == 1
    printed = capsys.readouterr().out
    report = printed[printed.index("FAIL: changed_answer") :]
    assert "- Refunded order 1842" in report and "Bye." in report


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ({"a": 1}, {"a": 1}, []),
        ({"a": "5"}, {"a": 5}, [("a", '"5"', "5")]),
        ({"a": 1}, {"b": 1}, [("a", "1", None), ("b", None, "1")]),
        ([1], [1, {"role": "user", "content": "hi"}], [("[1]", None, "user: hi")]),
        ({"a": None}, {"a": ""}, [("a", "null", '""')]),
    ],
)
def test_changed_fields(before: Any, after: Any, expected: list) -> None:
    assert [(item["field"], item["recorded"], item["new"]) for item in changed_fields(before, after)] == expected


def test_long_values_are_cut_around_the_difference() -> None:
    text = "x" * 5000
    [item] = changed_fields(text + "old" + text, text + "new" + text)
    assert "old" in item["recorded"] and "new" in item["new"]
    assert max(len(item["recorded"]), len(item["new"])) < 200


@pytest.mark.parametrize("extra", [[], ["--replay-only"]], ids=["check", "replay only"])
@pytest.mark.parametrize(
    "agent, message, expected_kind, expected_tested",
    [
        ("import sys\nsys.exit(0)\n", "the agent called sys.exit while agent.py was loading", "config_error", False),
        (
            "import sys\ndef run_agent(task):\n    sys.exit(0)\n",
            "the agent called sys.exit before it returned an answer",
            "agent_error",
            True,
        ),
        (
            "import sys\nfrom refund_agent import run_agent as demo\n"
            "def run_agent(task):\n"
            "    demo(task)\n    sys.exit()\n",
            "the agent called sys.exit before it returned an answer",
            "agent_error",
            True,
        ),
        (
            "import sys\nasync def run_agent(task):\n    sys.exit(0)\n",
            "the agent called sys.exit before it returned an answer",
            "agent_error",
            True,
        ),
    ],
    ids=["loading", "at once", "after the last call", "async"],
)
def test_an_agent_that_exits_fails_the_check(
    agent: str, message: str, expected_kind: str, expected_tested: bool, extra: list[str], tmp_path: Path, capsys
) -> None:
    assert gate(DEMO, tmp_path, *extra, agent=agent) == 1
    printed = capsys.readouterr().out
    assert "FAIL: " in printed and message in printed and "PASS" not in printed
    assert gate(DEMO, tmp_path, "--json", *extra, agent=agent) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert (
        verdict["schema_version"],
        verdict["mode"],
        verdict["first_drift"]["kind"],
        verdict["agent_tested"],
    ) == (VERDICT_SCHEMA, "agent", expected_kind, expected_tested)
    assert message in verdict["first_drift"]["context"]
    assert not (tmp_path / "replay.json").exists()


def test_an_agent_that_cannot_load_leaves_an_older_replay(tmp_path: Path) -> None:
    (tmp_path / "replay.json").write_text("{}", encoding="utf-8")
    assert gate(DEMO, tmp_path, agent="import sys\nsys.exit(0)\n") == 1
    assert (tmp_path / "replay.json").read_text(encoding="utf-8") == "{}"
