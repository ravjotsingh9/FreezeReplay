# Guide

New to FreezeReplay terms? See the [glossary](glossary.md) for definitions of span, recording, frozen run, fixture, drift, policy, and verdict.

## 1. Connect your agent

Wrap your model client with `freezereplay.openai.wrap(...)` (or `freezereplay.anthropic.wrap(...)`, or `freezereplay.litellm.wrap(...)` for Gemini and other providers) and decorate local tool functions with `@freezereplay.tool` (and optionally your entry point with `@freezereplay.agent`). During a live run, wrapped clients and tools return real responses and record OpenTelemetry GenAI spans. During `freezereplay check` (or `freezereplay.check(...)`), the same code gets its responses from the frozen recording.

Save this as `agent.py`:

```python
import json
from openai import OpenAI

import freezereplay

TASK = {"id": "weather-paris", "prompt": "What is the weather in Paris?"}
MODEL = "gpt-4o-mini"
client = freezereplay.openai.wrap(OpenAI())
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]


@freezereplay.tool
def get_weather(city: str) -> dict:
    """Replace this with your tool implementation."""
    return {"city": city, "sky": "sunny"}


@freezereplay.agent("weather")
def run_agent(task):
    messages = [{"role": "user", "content": task["prompt"]}]
    while True:
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content
        calls = [call.model_dump(exclude_none=True) for call in msg.tool_calls]
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": calls})
        for call in msg.tool_calls:
            result = get_weather(**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})


if __name__ == "__main__":
    with freezereplay.record_run() as exporter:
        answer = run_agent(TASK)
    print("wrote:", freezereplay.write_run(exporter.spans, TASK, answer, "runs/live.json"))
```

- **Message history:** You can also append the SDK's message object itself, as in `messages.append(message)`. A replayed message has the same fields as the live one.
- **Settings:** For OpenAI and Anthropic, every argument of `create` is compared, except labels (`metadata`), how the request is sent (`timeout`, `stream_options`, `extra_headers`, `extra_query`, and `workspace_id`), and arguments with the name of a credential, such as `auth_token`. `metadata` is also ignored for LiteLLM. If another setting changes on each run, such as `user`, allow that change in the [policy file](#allowed-fields).
- **What is wrapped:** Only `chat.completions.create` (OpenAI), `messages.create` (Anthropic), and `completion` and `acompletion` (LiteLLM) are recorded and replayed. Streaming (`stream=True`) stops a recording or a check. So do `parse`, `stream`, `with_raw_response`, and `with_streaming_response` next to `create`. Methods elsewhere on a client, such as `responses.create`, go to the live API, also during a check.
- **Anthropic:** Replace the client wrapper with `client = freezereplay.anthropic.wrap(Anthropic())` and call `client.messages.create(model=..., max_tokens=..., system=..., messages=..., tools=...)`.
- **Replayed responses:** During replay, `create` returns the SDK's own type (`ChatCompletion` or `Message`) with every field that was recorded, such as the finish reason and token details. Without the SDK installed, it returns an object with the same attributes. Response headers are not recorded, so `_request_id` is `None`.
- **Gemini and other providers through LiteLLM:** Use `llm = freezereplay.litellm.wrap(litellm)` and call `llm.completion(model="gemini/gemini-3.5-flash-lite", messages=..., tools=...)`, or `await llm.acompletion(...)`. During replay, both return a LiteLLM `ModelResponse` with the recorded finish reason, token details, and Gemini thought signatures. Send the model's message back unchanged, because Gemini can refuse a tool result without the signature. A check compares the settings for the model, but not the arguments that LiteLLM keeps for itself: credentials, URLs, headers, timeouts, retries, fallbacks, caching, prices, logging, and `metadata` are neither compared nor recorded. Calls that go to `litellm.completion` directly are not recorded, and run live during a check.
- **Async agents:** `AsyncOpenAI`, `AsyncAnthropic`, and `async def` tools work without extra setup. Write `async def run_agent(task):` and `await` the calls as usual. Parallel calls with `asyncio.gather(...)` also work.
- **Tool values:** `@freezereplay.tool` never changes what a tool takes or returns in a live run. To record a call, its arguments and result must be text, numbers, lists, objects with text keys, or models and dataclasses made of them. A call with another value, such as a `datetime`, still works, but `freeze` and `--update` refuse the recording and name the tool.
- **Tool results during a check:** The agent gets the recorded JSON data. A dataclass or model comes back as a dictionary, and a tuple as a list.
- **Final answer:** The value that the agent returns must be text or other plain JSON data.
- **Worker threads:** Calls in a `ThreadPoolExecutor` or `threading.Thread` get their responses from the recording too. Wait for your threads before the agent returns: a call that starts after the check has ended runs live.
- **Custom tool names:** Use `@freezereplay.tool(name="lookup_weather")` to override the recorded tool name.
- **Updating recordings:** `freezereplay.check("frozen/weather-paris.json", agent=run_agent, update=True)` (or `freezereplay check --update`) always runs live even if called inside an existing replay context.
- **No SDK dependency:** FreezeReplay does not require the `openai` or `anthropic` packages. It imports them only to build a replayed response. `freezereplay.litellm` imports `litellm` only when you call `wrap`.
- **File names:** Do not put a file named after a standard-library or installed module, such as `calendar.py` or `requests.py`, next to the entry point. `freezereplay` puts that folder first on `sys.path`, so your file would be imported instead.

If your process already has an OpenTelemetry `TracerProvider`, `setup_tracing` attaches to it and ignores the name you pass. The run then holds every span that starts on that provider and that its sampler keeps. Do not shut down a provider that your process still needs.

### Advanced / custom instrumentation

If FreezeReplay has no adapter for your provider, or you want to create the spans yourself, call `active_session()` from `freezereplay.replay`. It returns the bound `ReplaySession` during replay and `None` during a live run:

```python
from opentelemetry import trace

import freezereplay
from freezereplay import attr_value, record_run, write_run
from freezereplay.replay import active_session

TASK = {"id": "weather-paris", "prompt": "What is the weather in Paris?"}
MODEL = "my-model"
PROVIDER = "my-provider"


def call_live_model(model, messages):
    """Replace this with a call to your model."""
    usage = {"input_tokens": 10, "output_tokens": 5}
    if messages[-1]["role"] == "tool":
        message = {"role": "assistant", "content": "It is sunny in Paris.", "tool_calls": []}
    else:
        call = {"id": "call_1", "name": "get_weather", "arguments": {"city": "Paris"}}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return {"message": message, "usage": usage}


def run_tool(name, arguments):
    """Replace this with your tools."""
    return {"city": arguments["city"], "sky": "sunny"}


@freezereplay.agent("weather")
def run_agent(task):
    tracer = trace.get_tracer("weather-agent")
    messages = [{"role": "user", "content": task["prompt"]}]
    while True:
        message = call_model(tracer, messages)
        messages.append(message)
        if not message["tool_calls"]:
            return message["content"]
        for call in message["tool_calls"]:
            result = call_tool(tracer, call)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})


def call_model(tracer, messages):
    with tracer.start_as_current_span(f"chat {MODEL}") as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.provider.name", PROVIDER)
        span.set_attribute("gen_ai.request.model", MODEL)
        span.set_attribute("gen_ai.input.messages", attr_value(messages))
        session = active_session()
        if session is not None:
            fixture = session.serve("llm", {"model": MODEL, "input_messages": messages})
            message = fixture["output_messages"][0]
            usage = fixture.get("usage") or {}
        else:
            response = call_live_model(MODEL, messages)
            message = response["message"]
            usage = response["usage"]
        span.set_attribute("gen_ai.output.messages", attr_value([message]))
        span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
        span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
        return message


def call_tool(tracer, call):
    with tracer.start_as_current_span(f"execute_tool {call['name']}") as span:
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gen_ai.tool.name", call["name"])
        span.set_attribute("gen_ai.tool.call.id", call["id"])
        span.set_attribute("gen_ai.tool.call.arguments", attr_value(call["arguments"]))
        session = active_session()
        if session is not None:
            result = session.serve_tool(call["name"], call["arguments"])
        else:
            result = run_tool(call["name"], call["arguments"])
        span.set_attribute("gen_ai.tool.call.result", attr_value(result))
        return result


if __name__ == "__main__":
    with record_run() as exporter:
        answer = run_agent(TASK)
    print("wrote:", write_run(exporter.spans, TASK, answer, "runs/live.json"))
```

Rules for manual instrumentation:

- Encode messages, tool arguments, tool results, system instructions, and tool definitions with `attr_value`, which preserves whether each value is plain text or structured JSON data.
- Pass only JSON-serializable values (`str`, `int`, `float`, `bool`, `None`, `list`, and `dict`; `NaN`/`Infinity` are rejected).
- Always pass your agent's own configured model name as `model` in `session.serve(...)` and `gen_ai.request.model` so model changes are detected during replay.
- `run_agent` may be sync or `async def`; `session.serve(...)` and `session.serve_tool(...)` are synchronous, also inside `async def` functions, so call them without `await`.
- `active_session()` also works in a worker thread that has no context of its own: it returns the session of the running check. If more than one check or recording is running, it raises `FrozenRunMiss` instead, because the call could belong to any of them. To avoid that, start the thread with `contextvars.copy_context().run`. This also keeps the thread's spans below the agent's span.

The [HolmesGPT example](../examples/holmesgpt/README.md) uses these rules to connect the tool runner of an existing agent, and the LiteLLM adapter for its model calls.

## 2. Add the agent config

Save this as `freezereplay.agent.yaml` next to `agent.py`:

```yaml
schema_version: freezereplay.agent.v1
task_id: weather-paris
entry_point: agent.py
callable: run_agent
frozen: frozen/weather-paris.json
```

The first four keys are required. `frozen`, `replay` (the output file), and `policy` are optional paths. All paths are relative to this file.

## 3. Record, freeze, and check

```bash
python agent.py
freezereplay freeze
freezereplay check
```

`freeze` reads `runs/live.json` (or the file named by `--run`) and writes to the `frozen` path from `freezereplay.agent.yaml` when set (here, `frozen/weather-paris.json`), or `frozen/<task_id>.json` otherwise. Pass `--out <path>` or `--out-dir <dir>` to override the destination. [Review that file](recordings.md), then commit it. Keep `runs/` out of Git.

`check` finds `freezereplay.agent.yaml` in the working folder. On a pass, it prints a concise summary such as `PASS (3 calls, 0 drifts)` and exits `0` without leaving a replay file in the working tree unless `--out` or `replay` is set. It exits with another code on a failure. Pass `-v`/`--verbose` for the full span tree and JSON verdict on a pass, or [add `--json`](#read-the-verdict-in-another-program) to use the verdict in another program.

When you change the agent on purpose, pass `--update` (or `-u`) to re-record and overwrite the frozen recording in one command:

```bash
freezereplay check --update
```

Commit the updated recording with the code change. (You can still run your live script and `freezereplay freeze` separately if you prefer.)

### What is compared

A check compares the span tree structure (the names and order of model calls, tool calls, and their enclosing OpenTelemetry spans), the `final_answer`, and the following attributes:

| Attribute | Notes |
| --- | --- |
| `gen_ai.input.messages`, `gen_ai.output.messages` | On model calls |
| `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` | Arguments and results on tool calls only |
| `gen_ai.system_instructions`, `gen_ai.tool.definitions` | The system prompt and the tool list, if you store them outside the messages |
| `gen_ai.request.*` | The model name, and settings such as the temperature |
| `gen_ai.operation.name`, `gen_ai.agent.name`, `gen_ai.provider.name` | |
| `freezereplay.task.id`, `freezereplay.task.prompt`, `freezereplay.final_answer` | |

In `gen_ai.tool.definitions`, a tool parameter with a secret name, such as `password`, has every text and number in its schema redacted, so a check does not see when one of them changes.

All other span attributes are omitted from the frozen recording and normalized trace, so changes to them do not trigger drift. Token counts are evaluated separately under [token and cost limits](#token-and-cost-limits).

### Check options

| Option | Use |
| --- | --- |
| `--agent-config` | Path to an agent config file. Default: `./freezereplay.agent.yaml` if present |
| `--task` | Task ID to check. Defaults to `task_id` from an explicit `--frozen` recording, then `task_id` from `--agent-config` or `./freezereplay.agent.yaml` |
| `--frozen` | Path to the frozen recording JSON. Default: `frozen` in the agent config, then `frozen/<task>.json` |
| `--out` | Path to write the replay span tree JSON. Default: `replay` in the agent config, otherwise a temporary file removed after the check |
| `--policy` | Path to the policy file. Default: `policy` in the agent config, then `freezereplay.yaml`. Fails if a path named by `--policy` or the agent config is missing; if neither sets one and `freezereplay.yaml` is absent, built-in defaults apply |
| `--reference` | Optional reference run file to compare against instead of the frozen recording |
| `--replay-only` | Stop after frozen replay and skip normalization, tree comparison, and policy evaluation |
| `--self-replay` | Replay the frozen recording against itself instead of importing or running an agent. Cannot be combined with `--agent-config` |
| `-v`, `--verbose` | Print task details, the replay span tree, and the full JSON verdict on a pass |
| `-u`, `--update` | Re-record the agent live and overwrite the frozen recording. Cannot be combined with `--self-replay` |
| `--json` | Write only the JSON verdict to `stdout`, redirecting human-readable output and agent prints to `stderr` |

### Read the verdict in another program

```bash
freezereplay check --json > verdict.json
```

With `--json`, `stdout` emits a single JSON [verdict](glossary.md#verdict) object while human-readable status messages and agent output are redirected to `stderr`. Exit codes are unchanged (`0` on `pass`, `1` on `fail`).

- `schema_version` is `freezereplay.verdict.v1`.
- `verdict` is `"pass"` or `"fail"`. On failure, `first_drift` describes the primary cause with `kind` and `context`.
- `mode` is `"agent"` when checking an agent, or `"self_replay"` under `--self-replay`.
- `agent_tested` is `true` only when `mode` is `"agent"` and the agent callable was invoked. Failures before invocation (config error, missing or invalid recording, or import error) report `false`.
- `kind` on `first_drift` (and each entry in `failures`) is:
  - `"config_error"` for a missing or invalid agent config, policy, or redaction rule, a missing task or agent, an explicit agent config whose `task_id` does not match, or an `--out` path that collides with an input file.
  - `"recording_error"` for a missing, unreadable, invalid, or broken recording or reference file, or a recording whose `task_id` does not match `--task`.
  - `"agent_error"` for an unexpected exception raised while importing or running the agent (including `sys.exit` before returning an answer when no replay miss occurred; `sys.exit` while the agent file is loading is a `"config_error"`), or when the replay cannot be written because a value that must be redacted is still in it. For unexpected exceptions, `context` includes only the exception type name (unredacted message omitted) and the full traceback is written to `stderr`.
  - `"frozen_run_miss"` when the agent ran and diverged from a recorded call or left recorded calls unconsumed.
  - A comparison or policy drift kind (`changed_answer`, `changed_field`, `changed_arguments`, `missing_span`, `extra_span`, `reordered_children`, `renamed_span`, `token_budget`, `cost_budget`).
- `changing_values` is the number of [changing values](#values-that-change-on-every-run) that differed and were ignored. It is included only when the policy sets `changing_values` and tree comparison ran.
- `compare`, `token_delta`, and `cost_delta` are included only when tree comparison ran; they are omitted with `--replay-only` or when replay aborted early.
- `updated` (`true`) and `frozen_path` are included only after a successful `--update`.
- Invalid CLI flags leave `stdout` empty, print the argparse error to `stderr`, and exit with code `2`.
- `--json` redirects Python `sys.stdout` during the check; subprocesses spawned by the agent, direct writes to `sys.__stdout__`, background threads outliving the check, and `atexit` hooks can still write to `stdout`.

### Compare two run files

`freezereplay compare` compares two run files, such as two copies of `runs/live.json`, without running an agent:

```bash
freezereplay compare --reference runs/old.json --replay runs/live.json
```

It prints a JSON report (`freezereplay.compare.v1`) and exits `0` if the runs match or `1` if they differ. With `--policy <path>`, it applies that policy file and prints a [verdict](glossary.md#verdict) instead. It does not accept frozen runs; use `check` for those.

## 4. Run it in CI

Example for GitHub Actions:

```yaml
name: Agent check
on: pull_request
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip install openai git+https://github.com/ravjotsingh9/FreezeReplay.git
      - run: freezereplay check
        env:
          OPENAI_API_KEY: unused
```

Replace `openai` with your agent's own dependencies. `OpenAI()` refuses to start without a key, so the example sets a placeholder; replayed calls never use it. To keep results stable, add `@` and a commit SHA to the install URL. Do not record a new run in CI, because the check would then compare the agent with itself.

## Run checks from Python and pytest

### Programmatic `check()` API

Call `freezereplay.check(...)` to run a check in-process without shelling out or creating a `freezereplay.agent.yaml`:

```python
import freezereplay
from agent import run_agent

verdict = freezereplay.check("frozen/weather-paris.json", agent=run_agent)
assert verdict["verdict"] == "pass"
```

When `out` is omitted, `check()` writes the replay span tree to a temporary directory that is cleaned up before returning. Pass `agent_config=...` instead of `agent=...` to load the agent from YAML, or `update=True` to re-record the agent live and overwrite `frozen`.

Problems that FreezeReplay detects are returned as a `fail` verdict. An unexpected exception from the agent itself is not caught: `check()` raises it.

### Multi-task `pytest` plugin

FreezeReplay registers a `pytest11` plugin providing the `freezereplay_check` fixture, the `frozen_cases()` helper, and the `--freezereplay-update` option:

```python
import pytest

from freezereplay.pytest_plugin import frozen_cases
from agent import run_agent


@pytest.mark.parametrize("frozen", frozen_cases("frozen"), ids=lambda path: path.stem)
def test_agent_matches_recording(freezereplay_check, frozen):
    freezereplay_check(frozen, agent=run_agent)
```

Run the suite normally with `pytest`, or refresh recordings after an intentional change with `pytest --freezereplay-update`. When a check fails, the test fails with the formatted miss or drift details.

## Policy file

`freezereplay.yaml` is an optional [policy](glossary.md#policy) file. Without it, any [drift](glossary.md#drift) fails.

| Key | Default | Meaning |
| --- | --- | --- |
| `allowed_changed_fields` | `[]` | Span fields that may change, by full name. A value inside a field also works, such as `gen_ai.request.metadata.run_id` |
| `max_token_increase` | not set | Fail when total tokens grow by more than this. Needs `--reference` |
| `max_cost_increase` | not set | Fail when cost grows by more than this. Needs `--reference` |
| `cost_per_1k_input_tokens`, `cost_per_1k_output_tokens` | `0.0` | Rates used to compute cost |
| `changing_values` | `[]` | Values that may differ on each run, such as dates and IDs. See [Values that change on every run](#values-that-change-on-every-run) |
| `redact_*` | not set | Redaction rules. See [Recordings](recordings.md) |

An unknown key is an error, so a typo is not ignored.

### Allowed fields

The default list is empty. Your list replaces it:

```yaml
allowed_changed_fields:
  - gen_ai.request.temperature
```

In a normal `check`, `allowed_changed_fields` applies only to span attributes that replay does not stop on first:

- Span-only setup attributes: `gen_ai.system_instructions` and `gen_ai.tool.definitions`.
- Non-replayed request settings and metadata: `gen_ai.request.*` attributes other than `gen_ai.request.model` (for example, `gen_ai.request.temperature` or `gen_ai.request.metadata.run_id`).
- Provider label drift (such as `gen_ai.provider.name` when comparing against a run from another provider).

Prompt changes (`gen_ai.input.messages`), model changes (`gen_ai.request.model`), tool name or argument changes (`gen_ai.tool.name`, `gen_ai.tool.call.arguments`), and extra model or tool calls routed through FreezeReplay stop during replay before policy evaluation runs. Record the agent again when those intentionally change. For a date or an ID inside a prompt or a tool argument, use `changing_values`.

### Values that change on every run

Many agents put today's date, a time, or a random ID in a prompt or a tool call. List those kinds of values, and a check accepts a new one in the same place:

```yaml
changing_values:
  - date                       # 2026-12-30
  - time                       # 10:30, 10:30:00, 10:30:00.123Z, 10:30:00+02:00
  - uuid                       # 550e8400-e29b-41d4-a716-446655440000
  - run-id: \brun-[0-9]+\b     # your own, as in redact_patterns
```

With `date` in the list, `Today is 2026-12-30. Find open orders.` matches `Today is 2026-12-31. Find open orders.`, but not `Today is 2026-12-31. List all orders.` For a date-time such as `2026-12-30T10:30:00Z`, list both `date` and `time`.

- **Where it applies:** One list covers the whole run: prompts, system instructions, tool definitions, tool arguments, tool call IDs, the names of your own steps, and the final answer. It works inside longer text, lists, objects, and JSON text. A match is a whole value: `report_2026-12-30.csv` holds a date, and `12026-12-30` does not.
- **What is still compared:** All text around the values, how many there are, and their order. Also field names, numbers such as `5` or `20261230`, settings, the name of an agent, and the name of the model or tool that is called. A date there is often a version, as in `gpt-4o-2024-08-06`. Only the call itself is compared that way. In other places a name is text like any other, so with `date` a check accepts a new date in the name of a tool in the tool definitions, or in an earlier tool call in the messages.
- **What the agent gets:** The recorded answers, with their real values. The recording keeps them too.
- **Values that were equal** in the recording may differ in the check.
- **The result** says how many values differed and were ignored, as in `PASS (3 calls, 0 drifts, 2 changing values)`. The same change at several places counts once. When a check fails, the message shows the recorded value in place of the new one, so only the real change stands out.
- **Parallel calls:** A call gets the answer of an exact match first, and then of the first recorded call that fits. When parallel calls differ only in a changing value, they can get each other's answers. For example, calls for December 30 and 31 are recorded, and the next day the agent asks for December 31 and January 1. A later call that depends on those answers then fails. A fixed clock, as below, avoids this.
- **JSON text with a secret:** When the value of a secret field in JSON text is not text, as in `{"token": 5, "day": "2026-12-30"}`, the whole JSON text is compared exactly, so a new date there fails.
- **Other formats**, such as `12/30/2026`, `December 30`, or `Tuesday`, need a rule of your own. A length of time, such as `3 days ago`, is not covered. A pattern for any number would hide too much.

**This can hide a mistake.** With `date` in the list, a check also passes when the agent sends a wrong date, for example a wrong refund date in a tool argument. `time` also hides a changed time zone or form, such as `10:30:00+02:00` and `10:30:00+05:00`, or `10:30:00Z` and `10:30`. And it matches a score or a ratio such as `10:30`. So the setting is off by default. Do not use it when the agent works out dates or IDs that have to be right. Instead, fix the clock and the random IDs in your agent's own test, for example with [freezegun](https://github.com/spulec/freezegun), both when you record and when you check. Then every value is compared.

`redact_patterns` is for private data, not for this. It replaces a value in the recording, so the agent gets `<redacted:date:1>` back instead of a date, and values that were equal have to stay equal. If a value matches both, it is redacted.

`changing_values` applies to `freezereplay check`, `freezereplay.check()`, and the pytest plugin. `freezereplay compare` does not use it.

### Token and cost limits

Replay takes token counts from the recording. So a normal check does not see growth in calls that go through FreezeReplay. To use the limits, compare a new recording with a previous run. Keep a copy of the old run file, record and freeze again, then name the copy:

```bash
freezereplay check --reference runs/old.json
```

- Name a run file, such as a copy of `runs/live.json`, not a frozen file.
- This compares the whole path, not only tokens and cost. Any other difference from the old run, such as a changed prompt or model name, also fails unless the policy allows it.

### Format

The file is normal YAML, or JSON if its name ends in `.json`. `schema_version` must be `freezereplay.policy.v1`, or left out.

Put a `redact_patterns` or `changing_values` pattern in single quotes if it holds `: ` or ` #`, or starts with a special character such as `[`. For a pattern with a backslash, use single quotes or none. Aliases, tags, repeated keys, nested values, and values over several lines are errors.

## Public API

| Module | Names |
| --- | --- |
| `freezereplay` | `agent`, `anthropic`, `attr_value`, `check`, `litellm`, `openai`, `record_run`, `setup_tracing`, `tool`, `write_run`, `SCHEMA_VERSION`, `__version__` |
| `freezereplay.adapters.anthropic` | `wrap` (also re-exported as `freezereplay.anthropic`) |
| `freezereplay.adapters.litellm` | `wrap` (also re-exported as `freezereplay.litellm`) |
| `freezereplay.adapters.openai` | `wrap` (also re-exported as `freezereplay.openai`) |
| `freezereplay.adapters.tools` | `agent`, `tool` (also re-exported as `freezereplay.agent`, `freezereplay.tool`) |
| `freezereplay.check` | `check` |
| `freezereplay.pytest_plugin` | `frozen_cases`, `freezereplay_check` (pytest fixture), `pytest_addoption` (`--freezereplay-update`) |
| `freezereplay.record` | `attr_value`, `record_run`, `setup_tracing`, `write_run`, `decode_attribute`, `SCHEMA_VERSION`, `DEFAULT_OUT` |
| `freezereplay.redact` | `Redactor`, `Rules`, `load_rules`, `RedactionError` |
| `freezereplay.replay` | `active_session`, `ReplaySession`, `FrozenRunMiss`, `RecordedToolError` |

A supported name is deprecated in a release before it is removed or renamed. Every other Python name is internal and can change without notice. `SCHEMA_VERSION` is the version of the run file format, not of the package.
