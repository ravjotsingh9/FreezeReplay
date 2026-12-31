# Glossary

Core terms used across FreezeReplay's CLI, Python helpers, file schemas, and documentation.

## Span

An OpenTelemetry span emitted by an instrumented agent and serialized into a run's `trace` tree (`freezereplay/record.py`). FreezeReplay classifies spans whose `gen_ai.operation.name` attribute is `chat` or `execute_tool` as **call spans** (`freezereplay/tokens.py`); enclosing spans such as `invoke_agent` are **step spans** (`freezereplay/path.py`).

## Span tree

The hierarchical tree of spans (`trace.roots`) reconstructed from `parent_span_id` links and ordered by `start_time_unix_nano` (`freezereplay/record.py`). Before freezing or comparison, `path_roots` prunes the tree to keep only call spans and the step spans around them. It drops unrelated spans and spans nested inside a call, so a live recording and a replay have the same path (`freezereplay/path.py`).

## Recording (run)

A redacted JSON capture of one agent execution written by `write_run` (`schema_version: "freezereplay.run.v1"`, defaulting to `runs/live.json` for live runs; `freezereplay check` writes replays to a temporary file unless `--out` or `replay` is configured). It stores `task`, `final_answer`, `token_totals`, and the full `trace` span tree (`freezereplay/record.py`).

In CLI messages and docs, "recording" is also used broadly for either a raw run (`freezereplay.run.v1`) or a [frozen run](#frozen-run) (`freezereplay.frozen.v2`), since `load_recording` accepts both (`freezereplay/freeze.py`).

## Frozen run

The JSON file that you commit and that CI checks against. It is created by `freezereplay freeze` (`schema_version: "freezereplay.frozen.v2"`, defaulting to `frozen/<task_id>.json`). It extracts `task_id`, `task`, `final_answer`, flat indexed fixture lists (`llm_calls` and `tool_calls`), and the pruned `trace.roots` path referencing those fixtures by `call.kind` and `call.index` (`freezereplay/freeze.py`, `freezereplay/path.py`).

The file stores each different message once in `messages`, and each different value of the tool definitions and system instructions once in `tool_definitions` and `system_instructions`. Model calls and spans name these entries by number (`freezereplay/stored_once.py`). `load_recording` returns full calls, in the shape of the older `freezereplay.frozen.v1` format. See [how to read one](recordings.md#how-to-read-one).

## Fixture

A recorded call entry stored inside `llm_calls` or `tool_calls` in a [frozen run](#frozen-run) (`freezereplay/freeze.py`, `freezereplay/replay.py`):

- **Model fixture (`llm_calls`)**: `index`, `model`, `input_messages` (in the file, the numbers of its entries in `messages`), `output_messages`, and `usage` (`input_tokens`, `output_tokens`). The OpenAI, Anthropic, and LiteLLM adapters add `response`, the rest of the model's response.
- **Tool fixture (`tool_calls`)**: `index`, `name`, `arguments`, `result`, and optional `error` (`type`, `message`) when the recorded tool call raised an exception.

During replay, `ReplaySession` serves a deep copy of the matching fixture via the SDK adapters, `@tool`, or `active_session()` instead of calling a live model or tool.

## Placeholder

A numbered redaction token matching `<redacted:<rule>:<n>>` (for example, `<redacted:email:1>`) substituted before a run or frozen run is written (`freezereplay/redact/`). Within a recording, identical sensitive values receive the same number; during replay, a live value binds to the placeholder it matches on first use and must stay consistent in later calls.

## Changing value

A date, time, ID, or other text that a rule in `changing_values` matches (`freezereplay/redact/rules.py`). A check ignores a new value in the same place. Unlike a [placeholder](#placeholder), the real value stays in the recording, and the agent gets it back.

## Drift

Any difference detected by `compare_trees` between the normalized reference span tree and the normalized replay span tree (`freezereplay/compare.py`). Recorded comparison drift kinds are `changed_answer`, `reordered_children`, `renamed_span`, `missing_span`, `extra_span`, `changed_arguments`, and `changed_field`.

Compare with [frozen-run miss](#frozen-run-miss), which aborts replay before tree comparison runs, and policy budget failures (`token_budget`, `cost_budget` in `freezereplay/policy.py`).

## Frozen-run miss

A replay-time failure (`FrozenRunMiss`, reported with kind `frozen_run_miss`) raised when a live replay call does not match the next expected [fixture](#fixture), sends non-JSON data, or fails to make all recorded calls (`freezereplay/replay.py`, `freezereplay/check.py`). The first miss stops replay permanently so the agent cannot catch and mask it. Missing, mismatched, or invalid recordings raise `RecordingError` (`recording_error`) before the agent runs.

## Policy

An optional YAML (or `.json`) configuration file (`schema_version: "freezereplay.policy.v1"`, defaulting to `freezereplay.yaml`) that sets redaction rules (`redact_fields`, `redact_patterns`, `redact_off`, `redact_allow_credentials`), values that may change (`changing_values`), and check evaluation rules (`allowed_changed_fields`, `max_token_increase`, `max_cost_increase`, `cost_per_1k_input_tokens`, and `cost_per_1k_output_tokens`) (`freezereplay/policy.py`). When no policy file is specified and `freezereplay.yaml` is absent, strict defaults fail on any drift (`allowed_changed_fields` defaults to `[]`).

## Verdict

The JSON result object (`schema_version: "freezereplay.verdict.v1"`) produced by `freezereplay check` (written to stdout with `--json`). Its `verdict` field is `"pass"` or `"fail"`, accompanied by `first_drift`, `allowed`, `failures`, `mode` (`"agent"` or `"self_replay"`), and `agent_tested` (true only when `mode` is `"agent"` and the agent callable was invoked) (`freezereplay/policy.py`, `freezereplay/check.py`, `freezereplay/cli.py`). When tree comparison runs, it also includes `token_delta`, `cost_delta`, and `compare` (`schema_version: "freezereplay.compare.v1"`). When the policy sets `changing_values`, it also includes how many of them were ignored. After a successful `--update`, it includes `updated` and `frozen_path`. Early stops report distinct error kinds (`config_error`, `recording_error`, `agent_error`, or `frozen_run_miss`).

## Parallel group

A contiguous sequence of two or more sibling spans under the same parent (or root list) whose execution intervals (`start_time_unix_nano` to `end_time_unix_nano`) overlapped during the recorded run (`freezereplay/path.py`). Each member receives the same zero-based `parallel` integer group id in the frozen path. During replay and comparison, calls within the same parallel group may execute in any order without triggering a miss or drift (`freezereplay/replay.py`, `freezereplay/compare.py`).

## Agent config

A project YAML file (`schema_version: "freezereplay.agent.v1"`, defaulting to `./freezereplay.agent.yaml`) that binds a `task_id` to an agent `entry_point` and `callable`, with optional relative paths for `frozen`, `replay`, and `policy` (`freezereplay/agent_config.py`).

## Schema versions

| Artifact | Schema version | Default path |
| --- | --- | --- |
| Run / recording | `freezereplay.run.v1` | `runs/live.json` (temporary file for `check` replays) |
| Frozen run | `freezereplay.frozen.v2` (`freezereplay.frozen.v1` can still be read) | `frozen/<task_id>.json` |
| Agent config | `freezereplay.agent.v1` | `freezereplay.agent.yaml` |
| Policy | `freezereplay.policy.v1` | `freezereplay.yaml` |
| Verdict | `freezereplay.verdict.v1` | stdout under `--json` |
| Compare report | `freezereplay.compare.v1` | Nested under `compare` in verdict, or stdout of `freezereplay compare` |
