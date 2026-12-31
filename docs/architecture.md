# Architecture

FreezeReplay works on OpenTelemetry [span trees](glossary.md#span-tree) (see the [glossary](glossary.md) for core terms). The agent emits spans with GenAI attributes, and FreezeReplay records, replays, and compares them.

```mermaid
flowchart LR
    A[Agent, live run] -->|record| B[runs/live.json]
    B -->|freeze| C[frozen/task.json]
    C -->|replay| D[Agent, no live calls]
    D --> E[replay span tree]
    C --> F[normalize and compare]
    E --> F
    F -->|policy| G[PASS or FAIL]
```

## Steps

1. **Record.** Collect OpenTelemetry spans from a live agent run and serialize them as a span tree (`runs/live.json`).
2. **Freeze.** Extract model call spans, tool call spans, and their enclosing parent spans into a frozen fixture (`frozen/<task>.json`). Sibling calls whose timestamps overlap are assigned a shared `parallel` group ID. The file stores each different message once.
3. **Replay.** Execute the agent against the frozen fixture. Each model or tool request must match the next expected recorded call (or any unserved call in the active parallel group) to receive its recorded response. Values that `changing_values` covers may differ, and an exact match comes first. The first mismatch raises a `FrozenRunMiss`. The session then stays failed, so an agent that catches the exception cannot hide it.
4. **Normalize.** Remove span IDs and timestamps, and set token counts aside, so that two runs of the same path compare equal.
5. **Compare.** Put the recorded `changing_values` in place of the new ones, then diff the normalized reference and replay span trees and collect all structural and attribute drifts.
6. **Policy.** Filter drifts against `freezereplay.yaml` allowlists, enforce `max_token_increase` and `max_cost_increase`, and emit the final `PASS`/`FAIL` verdict.

Redaction runs before every file is written.

## Modules

| Module | Job |
| --- | --- |
| `record.py` | Collect spans and write a run |
| `freeze.py` | Turn a run into a frozen run, and load both |
| `stored_once.py` | Store each message, tool list, and instruction once in the file of a frozen run, and put the full calls back together |
| `path.py` | Extract execution paths, detect parallel call groups, and validate frozen call references |
| `agent_config.py` | Read `freezereplay.agent.yaml` and load the agent |
| `replay.py` | Bind the active `ReplaySession` via `contextvars`, serve recorded model and tool fixtures (including `serve_tool`), and detect mismatches |
| `adapters/` | First-party SDK adapters and decorators (`openai.py`, `anthropic.py`, `litellm.py`, `tools.py`, `_model_call.py`, `_common.py`) |
| `adapters/tools.py` | `@freezereplay.agent` and `@freezereplay.tool` decorators for recording and replaying local agents and tools |
| `adapters/openai.py` | OpenAI and OpenAI-compatible client adapter (`wrap`). Imports `openai` only to build a replayed response |
| `adapters/anthropic.py` | Anthropic client adapter (`wrap`). Imports `anthropic` only to build a replayed response |
| `adapters/litellm.py` | LiteLLM adapter (`wrap`) for Gemini and other providers. Imports `litellm` only when used |
| `adapters/_model_call.py` | Record and replay one model call, for all three model adapters |
| `adapters/_common.py` | Shared internal helpers for SDK adapters and decorators |
| `normalize.py` | Make two trees comparable |
| `compare.py` | List the differences |
| `policy.py` | Read `freezereplay.yaml` and decide the verdict |
| `redact/` | Redact secrets/PII with placeholders, match redacted inputs and `changing_values` during replay, and run pre-write scans |
| `report.py` | Explain a mismatch |
| `check.py` | Run every step of a check for both the in-process `check()` API and the command, re-record frozen runs for `--update`, and align a replay with its frozen recording or `--reference` run |
| `cli.py` | The commands, what they print, and their exit codes |
| `__main__.py` | Run the commands with `python -m freezereplay` |
| `pytest_plugin.py` | The `freezereplay_check` fixture, `frozen_cases()`, and `--freezereplay-update` |
| `files.py` | Read JSON and YAML files, and explain what is wrong with them |
| `tokens.py` | Find the model and tool calls, and add up their token counts |

The examples are not part of the package. `examples/refund/` holds the demo agent and its offline model. `examples/holmesgpt/` holds an adapter for an agent that calls models through LiteLLM and has its own tool runner.

## Design rules

- **Strict ordering by default.** Sequential calls must match in exact recorded order; only sibling calls within the same [parallel group](glossary.md#parallel-group) may execute in any order.
- **Exact payload matching.** Messages, tool arguments, tool results, system instructions, and tool definitions are compared verbatim (no fuzzy matching, whitespace normalization, or LLM-based equivalence). The only exceptions are redacted values, and the `changing_values` that a project lists. Text and structured values stay distinct.
- **Fail closed.** A missing agent, missing task, broken recording, missing explicitly named policy file, unreadable policy, or unknown policy key fails the command. Only an absent default `freezereplay.yaml` falls back to built-in defaults with a notice on `stderr`.
- **Never live by accident.** A call from a thread without a context goes to the running check. If more than one check or recording is running, it is refused.
- **Never break the agent.** A tool value that cannot be stored stops the recording, not the tool.
- **First miss is final.** A frozen-run miss stays failed for every subsequent call even if the agent catches the exception.
- **Offline replay.** Checks, tests, and the demo need no API key and make no live model or tool calls through FreezeReplay.
- **Redact then search.** Files are redacted, then searched, then written. A leftover credential blocks the write even if its rule is in `redact_off` (unless listed in `redact_allow_credentials`).
- **Redaction wins.** A value that is redacted is never treated as a changing value.
- **Calls required.** A recording with no `chat` or `execute_tool` span is refused by `freeze` and `check`.
- **Path integrity.** Loading a frozen run fails when the saved path and call lists disagree on order, tool names, or model names.
- **Provider names come from the agent.** During replay, `gen_ai.provider.name` is set by the wrapped client (its `provider` argument) or your own spans, as in a live run, and compared with the recording. Provider drift fails by default unless listed in `allowed_changed_fields`.
