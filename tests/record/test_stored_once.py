"""A frozen run stores each message once, and replay gets the full requests back."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

import freezereplay
from freezereplay.freeze import extract_frozen_run, load_recording, load_run, save_frozen_run, write_frozen_run
from freezereplay.record import attr_value, record_run, write_run
from freezereplay.redact import RedactionError, Rules, load_rules
from tests.helpers import DEMO_FROZEN, ROOT, TASK, Run, ScriptedLLM, ask, call, gate, together

OLD_FROZEN = ROOT / "tests" / "data" / "refund-1842.frozen.v1.json"
PROMPT = "You look at alerts, and explain what caused them."
RULES = "Answer in one sentence."
TOOLS = [{"name": "look", "description": "Look at one pod."}]
MAIL = "ana@example.com"

Message = dict[str, Any]
Agent = Callable[[dict[str, Any]], str]


def _result(step: int) -> str:
    return f"pod-{step} was restarted after it ran out of memory"


def _live(steps: int) -> Run:
    replies = [ask(call("look", step=step)) for step in range(steps)]
    llm = ScriptedLLM(*replies, ask(text="It needs more memory."))
    return Run(llm, lambda request: _result(request["arguments"]["step"]))


def _agent(steps: int | None = None, prompt: str = PROMPT, edit: Callable[[Run], None] | None = None) -> Agent:
    """Call one tool per step. With ``steps`` it runs live. ``edit`` can change the history before each model call."""

    def run_agent(task: dict[str, Any]) -> str:
        run = Run(provider=ScriptedLLM.provider) if steps is None else _live(steps)
        run.messages.insert(0, {"role": "system", "content": prompt})
        while True:
            if edit:
                edit(run)
            with run.step("turn") as span:
                span.set_attribute("gen_ai.tool.definitions", attr_value(TOOLS))
                span.set_attribute("gen_ai.system_instructions", attr_value(RULES))
                reply = run.chat(model="model-a")
            if not reply["tool_calls"]:
                return reply["content"]
            for request in reply["tool_calls"]:
                run.tool(request)

    return run_agent


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _freeze(agent: Agent, folder: Path) -> Path:
    with record_run() as exporter:
        answer = agent(TASK)
    return write_frozen_run(write_run(exporter.spans, TASK, answer, folder / "live.json"), folder)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sent(path: Path) -> list[Any]:
    """The messages of each model call, put back together."""
    return [item["input_messages"] for item in load_recording(path)["llm_calls"]]


# The file


def test_the_file_grows_in_line_with_the_steps(folder: Path) -> None:
    sizes = [_freeze(_agent(steps), folder).stat().st_size for steps in (20, 40, 80)]
    assert sizes[1] < 2.1 * sizes[0] and sizes[2] < 2.1 * sizes[1]


def test_what_is_sent_in_every_call_is_stored_once(folder: Path) -> None:
    text = _freeze(_agent(5), folder).read_text(encoding="utf-8")
    for repeated in (PROMPT, RULES, TOOLS[0]["description"]):
        assert text.count(repeated) == 1
    assert text.count(_result(0)) == 2  # The result of the tool, and the message to the model.


def test_the_messages_read_like_the_conversation(folder: Path) -> None:
    frozen = _read(_freeze(_agent(2), folder))
    assert frozen["schema_version"] == "freezereplay.frozen.v2"
    assert [(name, item["role"]) for name, item in frozen["messages"].items()] == [
        ("1", "system"),
        ("2", "user"),
        ("3", "assistant"),
        ("4", "tool"),
        ("5", "assistant"),
        ("6", "tool"),
    ]
    assert [item["input_messages"] for item in frozen["llm_calls"]] == [["1-2"], ["1-4"], ["1-6"]]
    assert list(frozen).index("messages") < list(frozen).index("llm_calls")


def test_the_full_run_comes_back(folder: Path) -> None:
    frozen = _freeze(_agent(3), folder)
    assert json.dumps(load_recording(frozen)) == json.dumps(extract_frozen_run(load_run(folder / "live.json")))


@pytest.mark.parametrize(
    "first, second",
    [
        ({"role": "user", "content": "a"}, {"role": "user", "content": "a", "name": "b"}),
        ({"role": "user", "content": 1}, {"role": "user", "content": True}),
        ({"role": "user", "content": 1}, {"role": "user", "content": 1.0}),
        ({"role": "user", "content": None}, {"role": "user"}),
        ({"role": "user", "content": "a"}, {"content": "a", "role": "user"}),
    ],
)
def test_messages_that_differ_are_not_merged(first: Message, second: Message, folder: Path) -> None:
    def run_agent(task: dict[str, Any]) -> str:
        run = Run(ScriptedLLM(ask(text="One."), ask(text="Two.")))
        run.chat(messages=[first])
        return run.chat(messages=[second])["content"]

    frozen = _freeze(run_agent, folder)
    assert len(_read(frozen)["messages"]) == 2
    assert json.dumps(_sent(frozen)) == json.dumps([[first], [second]])


@pytest.mark.parametrize("messages", ["just text", {"role": "user"}, [], ["1-2", "1"], [["1"], None, 3]])
def test_messages_of_any_shape_come_back(messages: Any, folder: Path) -> None:
    def run_agent(task: dict[str, Any]) -> str:
        run = Run(ScriptedLLM(ask(text="Done.")))
        with run.step("chat model-a") as span:
            span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.input.messages": attr_value(messages)})
            span.set_attribute("gen_ai.output.messages", attr_value([ask(text="Done.")]))
        return "Done."

    assert _sent(_freeze(run_agent, folder)) == [messages]


def test_a_secret_has_the_same_placeholder_in_each_place(folder: Path) -> None:
    def tell(run: Run) -> None:
        run.messages[1] = {"role": "user", "content": f"Write to {MAIL}."}
        if len(run.messages) > 2:
            run.messages.append({"role": "user", "content": f"Is {MAIL} right? Or bo@example.com?"})

    frozen = _freeze(_agent(3, edit=tell), folder)
    text = frozen.read_text(encoding="utf-8")
    assert "example.com" not in text
    assert set(re.findall(r"<redacted:[^>]*>", text)) == {"<redacted:email:1>", "<redacted:email:2>"}
    assert "Write to <redacted:email:1>." in text
    assert "Is <redacted:email:1> right? Or <redacted:email:2>?" in text
    assert freezereplay.check(frozen, _agent(edit=tell))["verdict"] == "pass"


@pytest.mark.parametrize("name", ["system_instructions", "definitions", "tool_definitions", "messages"])
def test_a_field_that_a_project_redacts_does_not_block_the_file(name: str, folder: Path) -> None:
    """The last search must not take a reference for a secret."""
    (folder / "freezereplay.yaml").write_text(f"redact_fields:\n  - {name}\n", encoding="utf-8")
    with record_run() as exporter:
        answer = _agent(2)(TASK)
    live = write_run(exporter.spans, TASK, answer, folder / "live.json")
    frozen = write_frozen_run(live, folder, load_rules())
    kept = {"system_instructions": RULES, "definitions": TOOLS[0]["description"], "messages": PROMPT}.get(name)
    assert kept is None or kept not in frozen.read_text(encoding="utf-8")
    if name != "messages":  # That hides the answers of the model too, so no agent can follow them.
        assert freezereplay.check(frozen, _agent())["verdict"] == "pass"
    assert freezereplay.check(frozen, _agent(2), update=True)["verdict"] == "pass"


def test_a_secret_in_what_is_stored_once_stops_the_file(folder: Path) -> None:
    full = load_recording(_freeze(_agent(2), folder))
    target = folder / "new.json"
    for place in ("message", "tools"):
        frozen = json.loads(json.dumps(full))
        if place == "message":
            frozen["llm_calls"][0]["input_messages"][0]["content"] += MAIL
        else:
            frozen["trace"]["roots"][0]["attributes"]["gen_ai.tool.definitions"][0]["password"] = "open sesame"
        with pytest.raises(RedactionError):
            save_frozen_run(target, frozen, Rules())
        assert not target.exists()


# Replay


def test_a_changed_prompt_names_the_call_the_message_and_the_text(folder: Path) -> None:
    frozen = _freeze(_agent(3), folder)
    failure = freezereplay.check(frozen, _agent(prompt=PROMPT.replace("alerts", "graphs")))["first_drift"]
    assert failure["kind"] == "frozen_run_miss"
    assert failure["step"].startswith("1 of 7, model call")
    (field,) = failure["fields"]
    assert "input_messages[0].content" in json.dumps(field)
    assert "alerts" in json.dumps(field) and "graphs" in json.dumps(field)


def _shorten(run: Run) -> None:
    if len(run.messages) > 6:
        del run.messages[2:4]


def _sum_up(run: Run) -> None:
    if len(run.messages) == 6:
        run.messages[2:] = [{"role": "user", "content": "Two pods were restarted."}]


@pytest.mark.parametrize("edit", [_shorten, _sum_up])
def test_an_agent_that_rewrites_its_history_passes(edit: Callable[[Run], None], folder: Path) -> None:
    frozen = _freeze(_agent(5, edit=edit), folder)
    texts = [json.dumps(item) for item in _read(frozen)["messages"].values()]
    assert len(texts) == len(set(texts))
    assert freezereplay.check(frozen, _agent(edit=edit))["verdict"] == "pass"
    assert freezereplay.check(frozen, _agent())["verdict"] == "fail"


def test_parallel_calls_pass_in_any_order(folder: Path) -> None:
    class Echo:
        provider = ScriptedLLM.provider
        both = Barrier(2)

        def chat(self, messages: list[Message]) -> dict[str, Any]:
            self.both.wait(timeout=10)  # So that the two calls overlap.
            return {"message": ask(text=messages[-1]["content"]), "usage": {"input_tokens": 2, "output_tokens": 1}}

    def run_agent(live: bool, topics: list[str], task: dict[str, Any]) -> str:
        run = Run(Echo() if live else None, provider=Echo.provider)
        start = [{"role": "system", "content": PROMPT}]
        asked = [partial(run.chat, "model-a", [*start, {"role": "user", "content": topic}]) for topic in topics]
        with run.step("both"):
            together(asked)
        return "Done."

    frozen = _freeze(partial(run_agent, True, ["pods", "nodes"]), folder)
    assert len(_read(frozen)["messages"]) == 3
    for topics in (["pods", "nodes"], ["nodes", "pods"]):
        verdict = freezereplay.check(frozen, partial(run_agent, False, topics))
        assert verdict["verdict"] == "pass", verdict["first_drift"]
    assert freezereplay.check(frozen, partial(run_agent, False, ["pods", "disks"]))["verdict"] == "fail"


# Older and broken files


def test_a_recording_in_the_first_format_still_works(tmp_path: Path) -> None:
    assert _read(OLD_FROZEN)["schema_version"] == "freezereplay.frozen.v1"
    assert _read(DEMO_FROZEN)["schema_version"] == "freezereplay.frozen.v2"
    assert load_recording(OLD_FROZEN) == load_recording(DEMO_FROZEN)
    agent = "import refund_agent as demo\n\ndef run_agent(task):\n"
    agent += "    return demo.run_agent({**task, 'prompt': 'Changed'})"
    for number, frozen in enumerate((OLD_FROZEN, DEMO_FROZEN)):
        assert gate(frozen, tmp_path / f"same_{number}") == 0
        assert gate(frozen, tmp_path / f"changed_{number}", agent=agent) == 1


def test_an_update_writes_the_new_format(folder: Path) -> None:
    path = _freeze(_agent(2), folder)
    path.write_text(json.dumps(load_recording(path)), encoding="utf-8")
    assert _read(path)["schema_version"] == "freezereplay.frozen.v1"
    assert freezereplay.check(path, _agent())["verdict"] == "pass"
    assert freezereplay.check(path, _agent(2), update=True)["verdict"] == "pass"
    assert _read(path)["schema_version"] == "freezereplay.frozen.v2"
    assert freezereplay.check(path, _agent())["verdict"] == "pass"


def test_a_number_that_is_used_twice_is_a_clear_error(folder: Path) -> None:
    """Such as after a merge. JSON would silently use the last one."""
    path = _freeze(_agent(2), folder)
    path.write_text(path.read_text(encoding="utf-8").replace('"4": {', '"3": {', 1), encoding="utf-8")
    failure = freezereplay.check(path, _agent(), task_id=TASK["id"])["first_drift"]
    assert failure["kind"] in ("recording_error", "config_error")
    assert "is broken: a name is written twice in one object: '3'" in failure["context"]


def _set_reference(frozen: dict[str, Any], value: Any) -> None:
    frozen["llm_calls"][1]["input_messages"] = value


def _set_tools(frozen: dict[str, Any], value: Any) -> None:
    frozen["trace"]["roots"][0]["attributes"]["gen_ai.tool.definitions"] = value


@pytest.mark.parametrize(
    "damage, message",
    [
        (
            partial(_set_reference, value=["1-9"]),
            "llm_calls[1].input_messages[0] points to 7, which is not in messages",
        ),
        (
            partial(_set_reference, value=["12"]),
            "llm_calls[1].input_messages[0] points to 12, which is not in messages",
        ),
        (
            partial(_set_reference, value=["1", "4-2"]),
            "llm_calls[1].input_messages[1] must be the number of an entry in messages",
        ),
        (partial(_set_reference, value=["first"]), "llm_calls[1].input_messages[0] must be the number"),
        (partial(_set_reference, value=[{"role": "user"}]), "llm_calls[1].input_messages[0] must be the number"),
        (partial(_set_reference, value=[1]), "llm_calls[1].input_messages[0] must be the number"),
        (lambda frozen: frozen.pop("messages"), "llm_calls[0].input_messages[0] points to 1, which is not in messages"),
        (lambda frozen: frozen.update(messages=[]), "messages in the file must be an object"),
        (lambda frozen: frozen["tool_definitions"].clear(), "points to 1, which is not in tool_definitions"),
        (partial(_set_tools, value="1-2"), "(tool_definitions) must be the number of an entry in tool_definitions"),
        (lambda frozen: frozen["messages"].update({"7": {}}), "nothing uses the entry '7' in messages"),
        (lambda frozen: frozen["tool_definitions"].update(x=[]), "nothing uses the entry 'x' in tool_definitions"),
        (lambda frozen: frozen.update(system_instructions="x"), "system_instructions in the file must be an object"),
    ],
)
def test_a_wrong_reference_is_a_clear_error(
    damage: Callable[[dict[str, Any]], Any], message: str, folder: Path
) -> None:
    path = _freeze(_agent(2), folder)
    frozen = _read(path)
    damage(frozen)
    path.write_text(json.dumps(frozen), encoding="utf-8")
    failure = freezereplay.check(path, _agent(), task_id=TASK["id"])["first_drift"]
    assert failure["kind"] == "recording_error"
    assert "is broken: " in failure["context"] and message in failure["context"]
