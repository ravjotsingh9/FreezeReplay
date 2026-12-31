"""``changing_values``: dates, times, and IDs that a check may ignore. Offline.

Each test records an agent, and checks it on "another day". The model clients are the real SDKs.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import litellm
import pytest
from anthropic import Anthropic
from openai import OpenAI

import freezereplay
from freezereplay.cli import main
from freezereplay.freeze import load_recording
from freezereplay.record import attr_value
from freezereplay.redact.rules import Rules
from freezereplay.replay import active_session
from tests.adapters.test_litellm import MODEL as GEMINI_MODEL
from tests.adapters.test_litellm import Gemini, reply
from tests.adapters.test_real_sdks import Server, completion, message
from tests.helpers import DEMO_CONFIG, Run, ScriptedLLM, ask, write_agent

Agent = Callable[[dict[str, Any]], Any]

ONE_DAY, NEXT_DAY = "2026-12-30", "2026-12-31"
ID_1 = "550e8400-e29b-41d4-a716-446655440000"
ID_2 = "7d444840-9dc0-41d1-b245-5ffdce74fad2"
ID_3 = "16fd2706-8baf-433b-82eb-8c7fada847da"
RUN_ID = {"run-id": r"\brun-[0-9]+\b"}
ALL = ("date", "time", "uuid", RUN_ID)


def policy(tmp_path: Path, *rules: Any, **options: Any) -> Path:
    """A policy file. A redactor without rules reads freezereplay.yaml by itself, so it has another name."""
    path = tmp_path / "policy.json"
    setting = {"changing_values": list(rules)} if rules else {}
    path.write_text(json.dumps({**setting, **options}), encoding="utf-8")
    return path


def record(tmp_path: Path, agent: Agent, rules: Path | None = None) -> Path:
    path = tmp_path / "frozen.json"
    verdict = freezereplay.check(path, agent=agent, task_id="task-1", policy=rules, update=True)
    assert verdict["verdict"] == "pass", verdict["first_drift"]
    return path


def check(tmp_path: Path, before: Agent, after: Agent, *rules: Any, **options: Any) -> dict[str, Any]:
    """Record the first agent, and check the second one."""
    path = policy(tmp_path, *rules, **options)
    return freezereplay.check(record(tmp_path, before, path), agent=after, policy=path)


def assert_passes(verdict: dict[str, Any], changed: int) -> None:
    assert verdict["verdict"] == "pass", verdict["first_drift"]
    assert verdict["changing_values"] == changed


def missed_fields(verdict: dict[str, Any]) -> list[dict[str, Any]]:
    """The changed fields of a check that stopped at a call. Any other failure is an error in the test."""
    first = verdict["first_drift"]
    assert first is not None and first["kind"] == "frozen_run_miss", first
    return first["fields"]


@freezereplay.tool
def save(value: Any) -> str:
    return "saved"


def saves(*values: Any) -> Agent:
    """An agent that only calls a tool, once for each value."""

    def agent(task: dict[str, Any]) -> str:
        for value in values:
            save(value)
        return "Done."

    return agent


SERVERS: list[Server] = []


@pytest.fixture(autouse=True)
def _close_servers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield
    while SERVERS:
        SERVERS.pop().close()


def server(*replies: dict[str, Any]) -> str:
    """The address of a server for one agent. It has no reply for a request that a check would send."""
    running = Server()
    running.replies = list(replies)
    SERVERS.append(running)
    return running.url


def openai_client(*replies: dict[str, Any]) -> Any:
    return freezereplay.openai.wrap(OpenAI(api_key="unused", max_retries=0, base_url=server(*replies)))


def asks(prompt: str, answer: str = "Done.", model: str = "gpt-4o-mini", **settings: Any) -> Agent:
    """An agent that asks the model one question."""
    client = openai_client(completion(content=answer))

    def agent(task: dict[str, Any]) -> str:
        messages = [{"role": "user", "content": prompt}]
        response = client.chat.completions.create(model=model, messages=messages, **settings)
        return response.choices[0].message.content

    return agent


# --- An unchanged agent on another day ---


def order_agent(day: str, run_id: str, find: str = "Find open orders") -> Agent:
    """Puts the date in its prompt and an ID in a tool argument, and sends its history with each request."""
    request = {"id": "call_1", "type": "function", "function": {"name": "find_orders", "arguments": "{}"}}
    client = openai_client(
        completion("tool_calls", content=None, tool_calls=[request]), completion(content="Two orders.")
    )

    @freezereplay.tool
    def find_orders(run_id: str) -> list[int]:
        return [1, 2]

    def agent(task: dict[str, Any]) -> str:
        messages: list[Any] = [{"role": "user", "content": f"Today is {day}. {find}."}]
        while True:
            answer = client.chat.completions.create(model="gpt-4o-mini", messages=messages).choices[0].message
            if not answer.tool_calls:
                return answer.content
            messages.append(answer)
            result = json.dumps(find_orders(run_id))
            messages.append({"role": "tool", "tool_call_id": answer.tool_calls[0].id, "content": result})

    return agent


def test_an_unchanged_agent_passes_on_another_day(tmp_path: Path) -> None:
    before, after = order_agent(ONE_DAY, ID_1), order_agent(NEXT_DAY, ID_2)
    assert_passes(check(tmp_path, before, after, "date", "uuid"), changed=2)


def test_a_changed_word_fails_and_only_that_is_shown(tmp_path: Path) -> None:
    before = order_agent(ONE_DAY, ID_1)
    after = order_agent(NEXT_DAY, ID_2, find="List all orders")
    [field] = missed_fields(check(tmp_path, before, after, "date", "uuid"))
    assert field["recorded"] == f"Today is {ONE_DAY}. Find open orders."
    assert field["new"] == f"Today is {ONE_DAY}. List all orders."


def test_an_unchanged_day_next_to_a_changed_message_is_not_shown(tmp_path: Path) -> None:
    before = saves({"day": ONE_DAY, "note": "a"})
    after = saves({"day": NEXT_DAY, "note": "b"})
    assert [item["field"] for item in missed_fields(check(tmp_path, before, after, "date"))] == ["arguments.value.note"]


@pytest.mark.parametrize("rules", [[], ["time", "uuid"]], ids=["no setting", "other rules"])
def test_a_new_date_fails_without_its_rule(rules: list[str], tmp_path: Path) -> None:
    before, after = order_agent(ONE_DAY, ID_1), order_agent(NEXT_DAY, ID_1)
    [field] = missed_fields(check(tmp_path, before, after, *rules))
    assert ONE_DAY in field["recorded"] and NEXT_DAY in field["new"]


# --- What a rule covers ---

SAME = [
    pytest.param(["date"], ONE_DAY, NEXT_DAY, 1, id="whole text"),
    pytest.param(["date"], f"It is {ONE_DAY}.", f"It is {NEXT_DAY}.", 1, id="end of a sentence"),
    pytest.param(["date"], f"report-{ONE_DAY}.csv", f"report-{NEXT_DAY}.csv", 1, id="file name"),
    pytest.param(["date"], f"report_{ONE_DAY}_1.csv", f"report_{NEXT_DAY}_1.csv", 1, id="date between underscores"),
    pytest.param(["date", "time"], f"{ONE_DAY}_10:00", f"{NEXT_DAY}_11:30", 2, id="date-time with an underscore"),
    pytest.param(["uuid"], f"run_{ID_1}_a", f"run_{ID_2}_a", 1, id="uuid between underscores"),
    pytest.param(["date"], f"今日は{ONE_DAY}です", f"今日は{NEXT_DAY}です", 1, id="no spaces"),
    pytest.param(["date"], f"{ONE_DAY}T10:00:00Z", f"{NEXT_DAY}T10:00:00Z", 1, id="only the date of a date-time"),
    pytest.param(["time"], f"{ONE_DAY}T10:00:00Z", f"{ONE_DAY}T11:30:12Z", 1, id="only the time of a date-time"),
    pytest.param(
        ["date", "time"], f"{ONE_DAY}T10:00:00Z", f"{NEXT_DAY}T11:30:12.123456Z", 2, id="date-time with a fraction"
    ),
    pytest.param(
        ["time", "date"],
        f"{ONE_DAY}T10:00:00.5+01:00",
        f"{NEXT_DAY}T11:30:12+02:00",
        2,
        id="date-time with an offset",
    ),
    pytest.param(["date", "time"], f"{ONE_DAY} 10:00:00", f"{NEXT_DAY} 11:30:12", 2, id="date-time with a space"),
    pytest.param(["time"], "From 09:00-12:00", "From 08:30-16:30", 2, id="range of times"),
    pytest.param(["uuid"], f"call-{ID_1}", f"call-{ID_2.upper()}", 1, id="uuid"),
    pytest.param([RUN_ID], "See run-1, run-2", "See run-7, run-812", 2, id="own rule"),
    pytest.param([{"code": "id=(?P<v>[0-9]+)"}], "id=5", "id=6", 1, id="own rule with a group"),
    pytest.param(
        ["date", {"due": "due [0-9-]+"}], f"due {ONE_DAY}", f"due {NEXT_DAY}", 1, id="two rules for one value"
    ),
    pytest.param(["date"], f"{ONE_DAY} to {ONE_DAY}", f"{ONE_DAY} to {NEXT_DAY}", 1, id="equal dates may differ"),
    pytest.param(["date"], f"{ONE_DAY} to {NEXT_DAY}", f"{NEXT_DAY} to {NEXT_DAY}", 1, id="dates may become equal"),
    pytest.param(["date"], [1, ONE_DAY, [ONE_DAY]], [1, NEXT_DAY, [NEXT_DAY]], 1, id="list"),
    pytest.param(["date"], {"a": {"day": ONE_DAY}}, {"a": {"day": NEXT_DAY}}, 1, id="object"),
    pytest.param(["date"], json.dumps({"day": ONE_DAY}), json.dumps({"day": NEXT_DAY}), 1, id="JSON text"),
    pytest.param(
        ["date"], json.dumps(["Log\n" + ONE_DAY]), json.dumps(["Log\n" + NEXT_DAY]), 1, id="new line in JSON text"
    ),
    pytest.param(
        ["date"],
        json.dumps({"note": json.dumps({"day": ONE_DAY})}),
        json.dumps({"note": json.dumps({"day": NEXT_DAY})}),
        1,
        id="JSON text in JSON text",
    ),
    pytest.param(
        ["date"],
        json.dumps({"a": f'say "{ONE_DAY}": ok'}),
        json.dumps({"a": f'say "{NEXT_DAY}": ok'}),
        1,
        id="quotes and a colon in JSON text",
    ),
    pytest.param(
        ["date"],
        json.dumps({"é\n😀": json.dumps({"😀 é\n": f"é 😀\n{ONE_DAY}"})}),
        json.dumps({"é\n😀": json.dumps({"😀 é\n": f"é 😀\n{NEXT_DAY}"})}),
        1,
        id="escapes in JSON text",
    ),
    pytest.param(
        ["date"], json.dumps(json.dumps({"a": ONE_DAY})), json.dumps(json.dumps({"a": NEXT_DAY})), 1, id="encoded twice"
    ),
]


@pytest.mark.parametrize(("rules", "before", "after", "changed"), SAME)
def test_a_changing_value_is_ignored(rules: list[Any], before: Any, after: Any, changed: int, tmp_path: Path) -> None:
    assert_passes(check(tmp_path, saves(before), saves(after), *rules), changed)


DIFFERENT = [
    pytest.param(["date"], f"Today is {ONE_DAY}.", "Today is .", id="missing date"),
    pytest.param(["date"], "Today is .", f"Today is {NEXT_DAY}.", id="extra date"),
    pytest.param(["date"], f"From {ONE_DAY}", f"From {ONE_DAY} {NEXT_DAY}", id="one more date"),
    pytest.param(["date"], f"From {ONE_DAY} {NEXT_DAY}", f"From {ONE_DAY}", id="one date less"),
    pytest.param(["date"], [ONE_DAY], [ONE_DAY, NEXT_DAY], id="longer list"),
    pytest.param(["date", "time"], f"{ONE_DAY} 10:00", f"10:00 {ONE_DAY}", id="other order"),
    pytest.param(["date"], f"{ONE_DAY}, order 7", f"{NEXT_DAY}, order 8", id="number next to a date"),
    pytest.param(["date"], f"{ONE_DAY} ", f"{NEXT_DAY}", id="space next to a date"),
    pytest.param(["date"], ONE_DAY, [NEXT_DAY], id="text and list"),
    pytest.param(["date"], {"day": ONE_DAY}, {"date": NEXT_DAY}, id="other field"),
    pytest.param(["date"], ONE_DAY, None, id="null"),
    # Parts of something longer.
    pytest.param(["date"], f"1{ONE_DAY}", f"1{NEXT_DAY}", id="digit before a date"),
    pytest.param(["date"], f"{ONE_DAY}1", f"{NEXT_DAY}1", id="digit after a date"),
    pytest.param(["date"], f"{ONE_DAY}-45", f"{NEXT_DAY}-45", id="number that goes on"),
    pytest.param(["date"], f"45-{ONE_DAY}", f"45-{NEXT_DAY}", id="number that starts earlier"),
    pytest.param(["date"], f"x{ONE_DAY}", f"x{NEXT_DAY}", id="word before a date"),
    pytest.param(["date"], f"x_1{ONE_DAY}", f"x_1{NEXT_DAY}", id="underscore and a digit before a date"),
    pytest.param(["date"], f"{ONE_DAY}1_x", f"{NEXT_DAY}1_x", id="digit and an underscore after a date"),
    pytest.param(["time"], "a_110:22", "a_110:23", id="underscore and a digit before a time"),
    pytest.param(["uuid"], f"run_{ID_1}0", f"run_{ID_2}0", id="underscore before something longer than a uuid"),
    pytest.param(["uuid"], f"run_a{ID_1}", f"run_a{ID_2}", id="underscore and a letter before a uuid"),
    pytest.param(["time"], "10:22:33:44:55:66", "11:22:33:44:55:66", id="network address"),
    pytest.param(["time"], "aa:bb:cc:dd:10:22", "aa:bb:cc:dd:10:23", id="end of a network address"),
    pytest.param(["time"], "10:00:00,5", "10:00:01,6", id="number after a time"),
    pytest.param(["time"], "10:00:00.5.1", "10:00:00.6.1", id="version after a time"),
    pytest.param(["uuid"], f"{ID_1}0", f"{ID_2}0", id="longer than a uuid"),
    # Not in one of the formats.
    pytest.param(["date"], "2026-13-30", "2026-13-31", id="no such month"),
    pytest.param(["date"], "2026-12-32", "2026-12-33", id="no such day"),
    pytest.param(["time"], "25:00", "26:00", id="no such hour"),
    pytest.param(["date"], "12/30/2026", "12/31/2026", id="slashes"),
    pytest.param(["date"], "December 30", "December 31", id="month name"),
    pytest.param(["date", "time"], "3 days ago", "4 days ago", id="length of time"),
    pytest.param(["uuid"], ID_1.replace("-", ""), ID_2.replace("-", ""), id="uuid without dashes"),
    # Only the values that the project named.
    pytest.param(["date"], f"{ONE_DAY}T10:00:00Z", f"{NEXT_DAY}T11:00:00Z", id="time without its rule"),
    pytest.param(["time"], f"{ONE_DAY}T10:00:00Z", f"{NEXT_DAY}T11:00:00Z", id="date without its rule"),
    # Numbers and names of fields.
    pytest.param([{"number": "[0-9]+"}], 5, 6, id="number"),
    pytest.param([{"number": "[0-9]+"}], json.dumps({"day 1": 5}), json.dumps({"day 2": 5}), id="part of a name"),
    pytest.param(["date"], {ONE_DAY: 5}, {NEXT_DAY: 5}, id="name in an object"),
    pytest.param(["date"], json.dumps({ONE_DAY: 5}), json.dumps({NEXT_DAY: 5}), id="name in JSON text"),
    pytest.param(
        ["date"],
        json.dumps({"note": json.dumps({ONE_DAY: 5})}),
        json.dumps({"note": json.dumps({NEXT_DAY: 5})}),
        id="name in JSON text in JSON text",
    ),
    pytest.param(
        ["date"], json.dumps({f'{ONE_DAY} "x"': 5}), json.dumps({f'{NEXT_DAY} "x"': 5}), id="name with a quote in it"
    ),
    pytest.param(
        ["date"], json.dumps(json.dumps({ONE_DAY: 5})), json.dumps(json.dumps({NEXT_DAY: 5})), id="name, encoded twice"
    ),
    pytest.param(
        ["date"],
        json.dumps({"a": json.dumps({"é\n" * 20: 1, ONE_DAY: 5}, ensure_ascii=False)}),
        json.dumps({"a": json.dumps({"é\n" * 20: 1, NEXT_DAY: 5}, ensure_ascii=False)}),
        id="name after escapes in JSON text in JSON text",
    ),
    pytest.param(
        ["date"],
        json.dumps({"a": json.dumps({"😀" * 20: 1, ONE_DAY: 5}, ensure_ascii=False)}),
        json.dumps({"a": json.dumps({"😀" * 20: 1, NEXT_DAY: 5}, ensure_ascii=False)}),
        id="name after emojis in JSON text in JSON text",
    ),
    # Text that looks like something put in place of a date.
    pytest.param(["date"], ONE_DAY, "date", id="name of the rule"),
    pytest.param(["date"], "<date>", ONE_DAY, id="marker in the recording"),
    pytest.param(["date"], ONE_DAY, "<date>", id="marker in the request"),
    pytest.param(["date"], ONE_DAY, "<redacted:date:1>", id="placeholder in the request"),
    pytest.param(["date"], ONE_DAY, "\0", id="null character"),
    # The rule finds one value on both sides, but not at the same place.
    pytest.param([{"odd": "9|(?<=5 )5"}], "5 5", "9 5", id="other place"),
]


@pytest.mark.parametrize(("rules", "before", "after"), DIFFERENT)
def test_any_other_change_fails(rules: list[Any], before: Any, after: Any, tmp_path: Path) -> None:
    assert missed_fields(check(tmp_path, saves(before), saves(after), *rules))


def test_a_missing_date_shows_the_dates_that_were_sent(tmp_path: Path) -> None:
    before, after = saves(f"From {ONE_DAY} to 2027-01-15"), saves(f"To {NEXT_DAY}")
    [field] = missed_fields(check(tmp_path, before, after, "date"))
    assert field["new"] == f"To {NEXT_DAY}"


# --- Names of models and tools, and settings ---


def test_a_date_in_the_model_name_is_compared(tmp_path: Path) -> None:
    before, after = asks("Hi", model="gpt-4o-2024-08-06"), asks("Hi", model="gpt-4o-2024-11-20")
    [field] = missed_fields(check(tmp_path, before, after, *ALL))
    assert (field["field"], field["recorded"], field["new"]) == ("model", "gpt-4o-2024-08-06", "gpt-4o-2024-11-20")


def test_a_date_in_the_tool_name_is_compared(tmp_path: Path) -> None:
    def agent(version: str) -> Agent:
        tool = freezereplay.tool(name=f"search-{version}")(lambda: "found")
        return lambda task: tool()

    [field] = missed_fields(check(tmp_path, agent(ONE_DAY), agent(NEXT_DAY), *ALL))
    assert field["field"] == "name"


def test_a_date_in_a_setting_is_compared(tmp_path: Path) -> None:
    before, after = asks("Hi", prompt_cache_key=f"v-{ONE_DAY}"), asks("Hi", prompt_cache_key=f"v-{NEXT_DAY}")
    verdict = check(tmp_path, before, after, *ALL)
    assert [item["field_path"] for item in verdict["failures"]] == [["gen_ai.request.prompt_cache_key"]]


# --- What the agent gets back ---


def test_the_agent_gets_the_recorded_values(tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []

    def agent(day: str) -> Agent:
        client = openai_client(completion(content=f"Due on {day}."))

        @freezereplay.tool
        def due_date(today: str) -> str:
            return today

        def run(task: dict[str, Any]) -> str:
            messages = [{"role": "user", "content": f"Today is {day}."}]
            response = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
            seen.append((response.choices[0].message.content, due_date(day)))
            return "Done."

        return run

    assert_passes(check(tmp_path, agent(ONE_DAY), agent(NEXT_DAY), "date"), changed=1)
    assert seen == [(f"Due on {ONE_DAY}.", ONE_DAY)] * 2


def test_the_recording_keeps_the_real_values(tmp_path: Path) -> None:
    before = record(tmp_path, order_agent(ONE_DAY, ID_1), policy(tmp_path, *ALL))
    recorded = load_recording(before)
    assert recorded["llm_calls"][0]["input_messages"][0]["content"] == f"Today is {ONE_DAY}. Find open orders."
    assert recorded["tool_calls"][0]["arguments"] == {"run_id": ID_1}
    text = before.read_bytes()
    assert_passes(
        freezereplay.check(before, agent=order_agent(NEXT_DAY, ID_2), policy=policy(tmp_path, *ALL)), changed=2
    )
    assert before.read_bytes() == text


# --- The final answer, and spans of the agent's own ---


def answers(answer: Any) -> Agent:
    def agent(task: dict[str, Any]) -> Any:
        save("x")
        return answer

    return freezereplay.agent("reporter")(agent)


@pytest.mark.parametrize(
    "answer",
    [lambda day: f"Done on {day}.", lambda day: json.dumps({"day": day}), lambda day: {"days": [day]}],
    ids=["text", "JSON text", "object"],
)
def test_a_date_in_the_final_answer_is_ignored(answer: Callable[[str], Any], tmp_path: Path) -> None:
    assert_passes(check(tmp_path, answers(answer(ONE_DAY)), answers(answer(NEXT_DAY)), "date"), changed=1)


def test_a_changed_final_answer_fails_and_only_that_is_shown(tmp_path: Path) -> None:
    before, after = answers(f"Refunded on {ONE_DAY}."), answers(f"Refused on {NEXT_DAY}.")
    verdict = check(tmp_path, before, after, "date")
    assert verdict["first_drift"]["kind"] == "changed_answer"
    assert {(item["reference"], item["replay"]) for item in verdict["failures"]} == {
        (f"Refunded on {ONE_DAY}.", f"Refused on {ONE_DAY}.")
    }


def own_spans(
    day: str, run_id: str, note: str = "Be brief", agent_name: str = "reporter", call_name: str = "chat own-model"
) -> Agent:
    """An agent that makes its spans itself, with the model and the tools of the test helpers."""

    def agent(task: dict[str, Any]) -> str:
        live = active_session() is None
        request = {"id": f"call-{run_id}", "name": "look_up", "arguments": {"day": day}}
        llm = ScriptedLLM(ask(text="Fine")) if live else None
        run = Run(llm, (lambda _: "found") if live else None, provider="own")
        with run.step(f"report {run_id}") as span:
            span.set_attribute("gen_ai.agent.name", agent_name)
            span.set_attribute("gen_ai.system_instructions", attr_value(f"Today is {day}. {note}."))
            span.set_attribute("gen_ai.tool.definitions", attr_value([{"name": "look_up", "description": day}]))
            run.tool(request, tell_model=False)
            with run.step("ask"):
                return ask_own_model(run, call_name, f"It is {day}.")

    return agent


def ask_own_model(run: Run, call_name: str, prompt: str) -> str:
    """A model call with the same names in a recording and a check."""
    with run.step(call_name) as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.request.model", "own-model")
        messages = [{"role": "user", "content": prompt}]
        span.set_attribute("gen_ai.input.messages", attr_value(messages))
        answer = run.call_model(messages)["message"]
        span.set_attribute("gen_ai.output.messages", attr_value([answer]))
    return answer["content"]


def test_spans_of_the_agent_itself(tmp_path: Path) -> None:
    before, after = own_spans(ONE_DAY, ID_1), own_spans(NEXT_DAY, ID_2)
    assert_passes(check(tmp_path, before, after, "date", "uuid"), changed=2)


def test_a_change_in_a_span_of_the_agent_itself_fails(tmp_path: Path) -> None:
    before, after = own_spans(ONE_DAY, ID_1), own_spans(NEXT_DAY, ID_2, note="Be kind")
    [failure] = check(tmp_path, before, after, "date", "uuid")["failures"]
    assert failure["field_path"] == ["gen_ai.system_instructions"]
    assert failure["reference"] == f"Today is {ONE_DAY}. Be brief."
    assert failure["replay"] == f"Today is {ONE_DAY}. Be kind."


def test_a_date_in_the_prompt_that_the_agent_span_holds(tmp_path: Path) -> None:
    def agent(day: str, note: str = "") -> Agent:
        inner = freezereplay.agent("reporter")(lambda task: save("x"))
        return lambda task: inner({**task, "prompt": f"Report of {day}{note}"})

    assert_passes(check(tmp_path, agent(ONE_DAY), agent(NEXT_DAY), "date"), changed=1)
    [failure] = check(tmp_path, agent(ONE_DAY), agent(NEXT_DAY, " and more"), "date")["failures"]
    assert failure["field_path"] == ["freezereplay.task.prompt"]


def test_a_date_in_the_agent_name_is_compared(tmp_path: Path) -> None:
    before = own_spans(ONE_DAY, ID_1, agent_name=f"v-{ONE_DAY}")
    after = own_spans(ONE_DAY, ID_1, agent_name=f"v-{NEXT_DAY}")
    [failure] = check(tmp_path, before, after, *ALL)["failures"]
    assert failure["field_path"] == ["gen_ai.agent.name"]


def test_a_date_in_the_span_name_of_a_call_is_compared(tmp_path: Path) -> None:
    before = own_spans(ONE_DAY, ID_1, call_name="chat own-model-2024-08-06")
    after = own_spans(ONE_DAY, ID_1, call_name="chat own-model-2024-11-20")
    assert check(tmp_path, before, after, *ALL)["first_drift"]["kind"] == "renamed_span"


# --- The other adapters ---


def anthropic_agent(day: str, note: str = "Be brief") -> Agent:
    client = freezereplay.anthropic.wrap(Anthropic(api_key="unused", max_retries=0, base_url=server(message())))

    def agent(task: dict[str, Any]) -> str:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=64,
            system=f"Today is {day}. {note}.",
            messages=[{"role": "user", "content": [{"type": "text", "text": f"Orders of {day}?"}]}],
        )
        return response.content[0].text

    return agent


def test_anthropic(tmp_path: Path) -> None:
    before, after = anthropic_agent(ONE_DAY), anthropic_agent(NEXT_DAY)
    assert_passes(check(tmp_path, before, after, "date"), changed=1)

    # The system prompt is not part of the request that a replay matches, so the comparison has to find this.
    after = anthropic_agent(NEXT_DAY, "Be kind")
    [failure] = check(tmp_path, anthropic_agent(ONE_DAY), after, "date")["failures"]
    assert failure["field_path"] == ["gen_ai.system_instructions"]
    assert failure["replay"] == f"Today is {ONE_DAY}. Be kind."


@pytest.fixture
def gemini(monkeypatch: pytest.MonkeyPatch) -> Iterator[Gemini]:
    running = Gemini()
    monkeypatch.setenv("GEMINI_API_BASE", running.url)
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    yield running
    running.close()


def test_litellm(gemini: Gemini, tmp_path: Path) -> None:
    def agent(day: str, find: str = "Find") -> Agent:
        def run(task: dict[str, Any]) -> str:
            messages = [{"role": "user", "content": f"Today is {day}. {find} open orders."}]
            response = freezereplay.litellm.wrap(litellm).completion(model=GEMINI_MODEL, messages=messages)
            return str(response.choices[0].message.content)

        return run

    gemini.replies = [reply({"text": "Two orders."})]
    rules = policy(tmp_path, "date")
    frozen = record(tmp_path, agent(ONE_DAY), rules)
    assert_passes(freezereplay.check(frozen, agent=agent(NEXT_DAY), policy=rules), changed=1)
    [field] = missed_fields(freezereplay.check(frozen, agent=agent(NEXT_DAY, "Close"), policy=rules))
    assert field["new"] == f"Today is {ONE_DAY}. Close open orders."


# --- Calls that ran in parallel ---


def numbered_tool() -> Callable[[str], str]:
    """Returns another result for each call of a recording."""
    results = iter(["first", "second"])

    @freezereplay.tool
    def start(name: str) -> str:
        return next(results)

    return start


def in_parallel(tmp_path: Path, *names: str) -> Path:
    """A recording of these calls, marked as parallel. Real threads would not have a fixed order."""
    start = numbered_tool()

    def agent(task: dict[str, Any]) -> str:
        for name in names:
            start(name)
        return "Done."

    path = record(tmp_path, agent)
    recorded = json.loads(path.read_text(encoding="utf-8"))
    for node in recorded["trace"]["roots"]:
        node["parallel"] = 0
    path.write_text(json.dumps(recorded), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("sent", "expected", "changed"),
    [
        (["run-8", "run-9"], ["first", "second"], 2),
        (["run-2", "run-1"], ["second", "first"], 0),
        (["run-2", "run-9"], ["second", "first"], 1),
    ],
    ids=["recorded order", "exact match first", "exact match, then the one that is left"],
)
def test_calls_that_become_equal_get_their_own_answers(
    sent: list[str], expected: list[str], changed: int, tmp_path: Path
) -> None:
    frozen = in_parallel(tmp_path, "run-1", "run-2")
    start, seen = numbered_tool(), []

    def agent(task: dict[str, Any]) -> str:
        seen.extend(start(name) for name in sent)
        return "Done."

    assert_passes(freezereplay.check(frozen, agent=agent, policy=policy(tmp_path, RUN_ID)), changed)
    assert seen == expected


def test_parallel_calls_in_another_order_on_another_day(tmp_path: Path) -> None:
    frozen = in_parallel(tmp_path, f"orders of {ONE_DAY}", f"refunds of {ONE_DAY}")
    start = numbered_tool()

    def agent(*names: str) -> Agent:
        return lambda task: [start(name) for name in names] and "Done."

    rules = policy(tmp_path, "date")
    after = agent(f"refunds of {NEXT_DAY}", f"orders of {NEXT_DAY}")
    assert_passes(freezereplay.check(frozen, agent=after, policy=rules), changed=1)

    twice = agent(f"orders of {NEXT_DAY}", f"orders of {NEXT_DAY}")
    assert missed_fields(freezereplay.check(frozen, agent=twice, policy=rules))


def test_parallel_steps_in_another_order_on_another_day(tmp_path: Path) -> None:
    def agent(*values: str) -> Agent:
        def run(task: dict[str, Any]) -> str:
            for value in values:
                with Run().step("worker"):
                    save(value)
            return "Done."

        return run

    rules = policy(tmp_path, "date")
    # Each step has its own date, so a step that is compared with the wrong one shows.
    frozen = record(tmp_path, agent(f"orders of {ONE_DAY}", f"refunds of {NEXT_DAY}"), rules)
    recorded = json.loads(frozen.read_text(encoding="utf-8"))
    for node in recorded["trace"]["roots"]:
        node["parallel"] = 0
    frozen.write_text(json.dumps(recorded), encoding="utf-8")
    after = agent("refunds of 2027-02-01", "orders of 2027-01-31")
    assert_passes(freezereplay.check(frozen, agent=after, policy=rules), changed=2)


def mark_parallel(frozen: Path) -> None:
    """Mark the steps of a recording as parallel at each level."""

    def mark(nodes: list[dict[str, Any]]) -> None:
        for node in nodes:
            node["parallel"] = 0
            mark(node.get("children", []))

    recorded = json.loads(frozen.read_text(encoding="utf-8"))
    mark(recorded["trace"]["roots"])
    frozen.write_text(json.dumps(recorded), encoding="utf-8")


def test_equal_answers_still_go_to_the_exact_match(tmp_path: Path) -> None:
    rules = policy(tmp_path, RUN_ID)
    frozen = record(tmp_path, saves("run-1", "run-2"), rules)
    mark_parallel(frozen)
    assert_passes(freezereplay.check(frozen, agent=saves("run-2", "run-1"), policy=rules), changed=0)


def test_parallel_calls_do_not_repeat_the_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    searched: Counter[str] = Counter()
    search = Rules.changing_spans

    def counted(self: Rules, text: str, *rest: Any) -> Any:
        searched[text] += 1
        return search(self, text, *rest)

    monkeypatch.setattr(Rules, "changing_spans", counted)
    rules = policy(tmp_path, "date")
    frozen = record(tmp_path, saves(*(f"{ONE_DAY} {number}" for number in range(12))), rules)
    mark_parallel(frozen)
    after = saves(*(f"{NEXT_DAY} {number}" for number in range(12)))
    assert_passes(freezereplay.check(frozen, agent=after, policy=rules), changed=1)
    assert max(searched.values()) <= 2  # Once in the replay, and once in the comparison after it.


def test_parallel_calls_inside_parallel_steps(tmp_path: Path) -> None:
    def agent(*steps: tuple[str, ...]) -> Agent:
        def run(task: dict[str, Any]) -> str:
            for values in steps:
                with Run().step("worker"):
                    for value in values:
                        save(value)
            return "Done."

        return run

    rules = policy(tmp_path, "date")
    frozen = record(
        tmp_path,
        agent(("a of 2026-12-01", "b of 2026-12-02"), ("a of 2026-12-03", "c of 2026-12-04")),
        rules,
    )
    mark_parallel(frozen)
    after = agent(("a of 2027-01-03", "c of 2027-01-04"), ("b of 2027-01-02", "a of 2027-01-01"))
    assert_passes(freezereplay.check(frozen, agent=after, policy=rules), changed=4)


# --- Redaction comes first ---


def test_a_secret_that_matches_a_rule_is_still_redacted(tmp_path: Path) -> None:
    rules = policy(tmp_path, *ALL, redact_patterns=[{"birthday": "born [0-9-]+"}])

    def agent(key: str, day: str) -> Agent:
        return saves({"api_key": key, "on": day}, f"password={key} on {day}", f"born {ONE_DAY}")

    frozen = record(tmp_path, agent(ID_1, ONE_DAY), rules)
    text = frozen.read_text(encoding="utf-8")
    assert ID_1 not in text and f"born {ONE_DAY}" not in text and "<redacted:birthday:1>" in text
    assert json.loads(text)["tool_calls"][0]["arguments"]["value"]["on"] == ONE_DAY

    out = tmp_path / "replay.json"
    verdict = freezereplay.check(frozen, agent=agent(ID_2, NEXT_DAY), policy=rules, out=out)
    assert_passes(verdict, changed=1)
    assert ID_2 not in out.read_text(encoding="utf-8") and ID_2 not in json.dumps(verdict)


SECRETS = [
    pytest.param(lambda key: {"api_key": key}, id="field"),
    pytest.param(lambda key: f"password={key}", id="text"),
    pytest.param(lambda key: json.dumps({"password": [key]}), id="list in JSON text"),
]


@pytest.mark.parametrize("secret", SECRETS)
def test_a_secret_must_stay_the_same_also_if_a_rule_matches_it(secret: Callable[[str], Any], tmp_path: Path) -> None:
    before, after = saves(secret(ID_1), secret(ID_1)), saves(secret(ID_2), secret(ID_3))
    verdict = check(tmp_path, before, after, "uuid")
    assert missed_fields(verdict)
    assert ID_2 not in json.dumps(verdict) and ID_3 not in json.dumps(verdict)


@pytest.mark.parametrize("secret", SECRETS)
def test_a_secret_in_a_recording_that_was_not_redacted(secret: Callable[[str], Any], tmp_path: Path) -> None:
    frozen = record(tmp_path, saves("?"))
    old = json.loads(frozen.read_text(encoding="utf-8"))
    old["tool_calls"][0]["arguments"]["value"] = secret(ID_1)
    frozen.write_text(json.dumps(old), encoding="utf-8")
    rules = policy(tmp_path, "uuid")
    assert freezereplay.check(frozen, agent=saves(secret(ID_1)), policy=rules)["verdict"] == "pass"
    assert missed_fields(freezereplay.check(frozen, agent=saves(secret(ID_2)), policy=rules))


KEY = "sk-" + "a1B2" * 8
ACCESS_KEY = "AKIA" + "Q7W2" * 4


@pytest.mark.parametrize(
    ("pattern", "before", "after"),
    [
        pytest.param(r"run-[0-9]+\s*", "run-1!", f"run-2 {KEY}", id="space after the value"),
        pytest.param(r"\s*run-[0-9]+", "run-1", f"{ACCESS_KEY} run-2", id="space before the value"),
        pytest.param(r"run-[0-9]+\W*", "run-1", f'run-2: "{KEY}"', id="quote after the value"),
        pytest.param(r"run-[0-9]+( password=)?", "run-1", "run-2 password=hunter2hunter2", id="name of the secret"),
        pytest.param(
            r"run-[0-9]+\S*", "run-1", '{"password": ["hunter2hunter2"], "a": "run-2"}', id="end of the JSON text"
        ),
    ],
)
def test_a_replaced_value_does_not_change_what_is_redacted(
    pattern: str, before: str, after: str, command: Any, tmp_path: Path
) -> None:
    secret = next(value for value in ("hunter2", KEY[3:], ACCESS_KEY) if value in after)
    rules = f"changing_values:\n  - run-id: '{pattern}'\n"
    out = tmp_path / "replay.json"

    assert secret not in command([before], [after], "--out", str(out), rules=rules)
    assert secret not in command([before], [after], "--json", "--out", str(out), rules=rules)
    assert not out.exists()

    path = tmp_path / "rules.yaml"
    path.write_text(rules, encoding="utf-8")
    verdict = freezereplay.check(record(tmp_path, answers(before), path), agent=answers(after), policy=path, out=out)
    assert verdict["first_drift"]["kind"] == "changed_answer"
    assert secret not in json.dumps(verdict) and secret not in out.read_text(encoding="utf-8")


def test_a_redacted_value_and_a_date_in_one_text(tmp_path: Path) -> None:
    def agent(mail: str, day: str, last: str = "") -> Agent:
        def run(task: dict[str, Any]) -> str:
            save(f"Mail {mail} on {day}")
            save({mail: day})
            return f"Sent on {day} to {last or mail}, copy to copy-{mail}"

        return run

    before = agent("ann@example.com", ONE_DAY)
    assert_passes(check(tmp_path, before, agent("bob@example.com", NEXT_DAY), "date"), changed=1)
    verdict = check(tmp_path, before, agent("bob@example.com", NEXT_DAY, last="eve@example.com"), "date")
    assert verdict["first_drift"]["kind"] == "changed_answer"


# --- The result ---

# It reads the dates from a file. Python could take a changed agent.py from its cache, if the size and second are the same.
COMMAND_AGENT = """
import json
from pathlib import Path

import freezereplay

@freezereplay.tool
def save(days):
    return "saved"

def run_agent(task):
    save(json.loads(Path("days.json").read_text(encoding="utf-8")))
    return "Done."
"""


@pytest.fixture
def command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Any:
    """Records an agent that saves some dates, and runs the command on one that saves others."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "frozen").mkdir()
    write_agent(tmp_path, "task-1", COMMAND_AGENT)

    def run(before: list[str], after: list[str], *options: str, rules: str = "changing_values: [date]\n") -> str:
        (tmp_path / "freezereplay.yaml").write_text(rules, encoding="utf-8")
        (tmp_path / "days.json").write_text(json.dumps(before), encoding="utf-8")
        assert main(["check", "--update"]) == 0
        (tmp_path / "days.json").write_text(json.dumps(after), encoding="utf-8")
        capsys.readouterr()
        main(["check", *options])
        return capsys.readouterr().out

    return run


def test_the_command_counts_the_values_that_differed(command: Any) -> None:
    assert command([ONE_DAY], [NEXT_DAY]) == "PASS (1 call, 0 drifts, 1 changing value)\n"
    # The same change at two places is one value.
    assert command([ONE_DAY] * 2, [NEXT_DAY] * 2) == "PASS (1 call, 0 drifts, 1 changing value)\n"
    assert command([ONE_DAY] * 2, [NEXT_DAY, "2027-01-01"]) == "PASS (1 call, 0 drifts, 2 changing values)\n"


def test_the_command_says_nothing_new_when_no_value_differed(command: Any) -> None:
    assert command([ONE_DAY], [ONE_DAY]) == "PASS (1 call, 0 drifts)\n"
    assert command([ONE_DAY], [ONE_DAY], rules="") == "PASS (1 call, 0 drifts)\n"


def test_the_json_verdict_has_the_count_only_with_the_setting(command: Any) -> None:
    assert json.loads(command([ONE_DAY], [NEXT_DAY], "--json"))["changing_values"] == 1
    with_setting = json.loads(command([ONE_DAY], [ONE_DAY], "--json"))
    without = json.loads(command([ONE_DAY], [ONE_DAY], "--json", rules=""))
    assert with_setting == {**without, "changing_values": 0}
    assert "changing_values" not in without


def test_the_command_shows_a_real_change_and_not_the_date(command: Any) -> None:
    shown = command([f"{ONE_DAY}: open"], [f"{NEXT_DAY}: closed"])
    assert "FAIL: frozen-run miss" in shown
    assert f"- {ONE_DAY}: open" in shown and f"+ {ONE_DAY}: closed" in shown and NEXT_DAY not in shown


def test_a_replay_without_a_comparison(command: Any) -> None:
    assert command([ONE_DAY], [NEXT_DAY], "--replay-only") == "PASS (1 call, replay only)\n"


def test_an_old_recording_passes_with_the_setting_too(tmp_path: Path) -> None:
    assert_passes(freezereplay.check(agent_config=DEMO_CONFIG, policy=policy(tmp_path, *ALL)), changed=0)


def test_a_reference_run_from_another_day(tmp_path: Path) -> None:
    rules = policy(tmp_path, "date")
    old_run = tmp_path / "old.json"
    freezereplay.check(record(tmp_path, asks(f"It is {ONE_DAY}"), rules), agent=asks(f"It is {ONE_DAY}"), out=old_run)
    new = record(tmp_path, asks(f"It is {NEXT_DAY}"), rules)
    verdict = freezereplay.check(new, agent=asks(f"It is {NEXT_DAY}"), policy=rules, reference=old_run)
    assert_passes(verdict, changed=1)


# --- Mistakes in the setting ---


@pytest.mark.parametrize(
    ("rules", "problem"),
    [
        ("[dat]", "changing_values has no rule called dat. Rules: date, time, uuid"),
        ("['\\brun-[0-9]+\\b']", "To add a rule of your own, write `name: pattern`"),
        ("date", "changing_values must be a list"),
        ("[date, date]", "changing_values uses a name twice, or the name of a built-in rule"),
        ("[date, {date: x}]", "changing_values uses a name twice, or the name of a built-in rule"),
        ("[{date: x}]", "changing_values uses a name twice, or the name of a built-in rule"),
        ("['a: x', 'a: y']", "changing_values uses a name twice, or the name of a built-in rule"),
        ("['a: (']", "changing_values a is not a valid pattern"),
        ("['a: x*']", "changing_values a matches empty text"),
        ('["a: \\bx"]', "changing_values a holds a backspace"),
        ("['a:']", "write each changing_values item as `name: pattern`"),
        ("['Run ID: x']", "write each changing_values item as `name: pattern`"),
        ("[{a: x, b: y}]", "changing_values must be one value, or a flat list"),
    ],
)
def test_a_wrong_rule_is_an_error(rules: str, problem: str, tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text("schema_version: freezereplay.policy.v1\n", encoding="utf-8")
    frozen = record(tmp_path, saves("x"), path)
    before = frozen.read_bytes()
    path.write_text(f"changing_values: {rules}\n", encoding="utf-8")
    ran: list[str] = []
    for update in (False, True):
        verdict = freezereplay.check(frozen, agent=lambda task: ran.append("ran"), policy=path, update=update)
        assert verdict["first_drift"]["kind"] == "config_error"
        assert problem in verdict["first_drift"]["context"] and str(path) in verdict["first_drift"]["context"]
    assert not ran and frozen.read_bytes() == before


@pytest.mark.parametrize("item", ["code: 0x1F", "'code: 0x1F'", "{code: 0x1F}"])
def test_a_pattern_keeps_its_exact_text(item: str, tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(f"changing_values:\n  - {item}\n  - date\n", encoding="utf-8")
    frozen = record(tmp_path, saves("0x1F"), path)
    assert_passes(freezereplay.check(frozen, agent=saves("0x1F"), policy=path), changed=0)
    assert missed_fields(freezereplay.check(frozen, agent=saves("31"), policy=path))
