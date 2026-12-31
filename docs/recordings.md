# Recordings

A frozen run is a JSON file that you commit. It can hold prompts, customer data, and tool results. Review it like code. See the [glossary](glossary.md) for how a raw [recording / run](glossary.md#recording-run) (`freezereplay.run.v1`) differs from a [frozen run](glossary.md#frozen-run) (`freezereplay.frozen.v2`).

## How to read one

An agent sends the whole conversation again with every model call. The file stores each different message once, in `messages`, in the order in which they were first sent. Each model call lists the messages that it sent:

```json
{
  "messages": {
    "1": {"role": "system", "content": "You are ..."},
    "2": {"role": "user", "content": "Alert: ..."},
    "3": {"role": "assistant", "tool_calls": ["..."]},
    "4": {"role": "tool", "content": "..."}
  },
  "llm_calls": [
    {"index": 0, "input_messages": ["1-2"], "output_messages": ["..."]},
    {"index": 1, "input_messages": ["1-4"], "output_messages": ["..."]}
  ]
}
```

- `"1-4"` stands for messages 1 to 4. An agent that shortens its history has a list such as `["1", "4-6"]`.
- Two messages that differ in any way, such as one field or the order of the fields, are stored separately.
- Tool definitions and system instructions are stored once too, in `tool_definitions` and `system_instructions`. A span in `trace` names the entry that it used, such as `"gen_ai.tool.definitions": "1"`.
- A model's answer is in `output_messages` of its call, and a tool's result in `result` of its call. Both usually appear again in `messages`, as the agent sent them to the model. Agents often change them first, so review both.

A check puts the full requests back together when it loads the file. A failed check names the call and the position of the message in that request, such as `input_messages[0]`.

Recordings in the first format, `freezereplay.frozen.v1`, store every request in full. They still work. `freeze` and `check --update` write the new format.

## Keeping recordings small

`freezereplay.frozen.v2` shrinks a recording by storing each distinct entry once, not by compressing text. How your agent builds its requests decides how much gets reused:

- **Put shared context in its own message.** Deduplication matches whole messages, not substrings. If several phases or subagents share the same evidence, documents, or summary, send that shared block as its own message (for example, `[system, shared_context, task_prompt]`) instead of concatenating it with a different prefix or suffix on each call. Otherwise every call stores a separate full copy of the shared block.
- **Keep earlier messages unchanged across turns.** Two messages are stored once only when their JSON is identical, including field names and field order. Avoid mutating earlier messages in place or re-serializing objects with changing key order.
- **Keep system instructions and tool definitions stable.** `system_instructions` and `tool_definitions` are each stored once as a whole. Putting per-turn values (such as a timestamp or step count) in the system prompt, or building the tool list in a different order on each call, stores a new copy for every call.
- **Bound noisy tool outputs at the tool boundary.** FreezeReplay never truncates tool results and stores each raw result in `tool_calls` (and again in `messages` when the agent sends it to the model). If a tool returns large logs or raw dumps that your agent later trims before prompting the model, bounding the tool output itself keeps both `tool_calls` and `messages` small.

## Before you commit one

1. Read the whole file. **Redaction cannot find every secret or all personal data.** Names, phone numbers, and customer data stay unless you add a rule.
2. Add rules to `freezereplay.yaml` for what is left, and freeze the run again.
3. Commit the frozen run. Delete the original run file, or keep it out of Git.

## What is redacted

Before any run or frozen recording is written to disk, FreezeReplay scans both structured fields and JSON-encoded string attributes for:

- known credential formats (such as API keys and bearer tokens)
- values under sensitive field names (such as `password` and `authorization`)
- email addresses

Each matched value is replaced with a numbered [placeholder](glossary.md#placeholder) such as `<redacted:email:1>`. Task IDs, token counts, and numeric request settings (such as `gen_ai.request.max_tokens`) are exempt from redaction, unless the setting has a secret name.

## Your own rules

```yaml
redact_fields:              # field names whose value is always replaced
  - home_address
redact_patterns:            # name: regular expression
  - customer-number: \bC-\d{6}\b
redact_off:                 # built-in rules to turn off
  - email
```

The built-in rules are `secret-field`, `email`, and one for each credential format, listed in `freezereplay/redact/rules.py`.

### Where the rules are read from

`check` and `freeze` read `--policy`, then `policy` in `freezereplay.agent.yaml` (or `--agent-config`), then `./freezereplay.yaml`. If a policy file is named with `--policy` or in `freezereplay.agent.yaml` and does not exist, the command fails. If neither names one and `freezereplay.yaml` is absent, only the built-in rules apply.

```bash
freezereplay freeze --policy conf/policy.yaml
```

Only direct `write_run` calls in Python without a `redactor` read `./freezereplay.yaml` directly:

```python
from freezereplay import write_run
from freezereplay.redact import Redactor, load_rules

write_run(spans, task, answer, "runs/live.json", redactor=Redactor(load_rules("conf/policy.yaml")))
```

For direct `write_run` calls (or `load_rules` without `required=True`), if the file does not exist, only the built-in rules apply. Check the path.

## Pre-write final scan

Immediately before writing a file, FreezeReplay runs a final validation pass (`refuse_credentials`) over the serialized payload. If any unredacted sensitive value remains, the write is aborted with a `RedactionError` naming the rule and field path (never the secret value itself):

- **Known credential formats**, even if the rule is listed in `redact_off` (to intentionally retain one, list the rule in both `redact_off` and `redact_allow_credentials`).
- **Secret field values**, unless `secret-field` is in `redact_off` (custom names in `redact_fields` are always enforced).
- **Email addresses**, unless `email` is in `redact_off`.

This final scan does not re-run custom `redact_patterns`. In exempt fields such as `task_id`, it checks only for known credential formats.

## Redacted values during a check

During replay, recorded responses return placeholders (such as `<redacted:email:1>`) instead of the original sensitive values. When your agent sends a real secret or email in a request, FreezeReplay binds that concrete value to the corresponding placeholder on first encounter and requires all subsequent occurrences of that placeholder to match the same value. So a check sees when a value changes partway through a run, but not when a different value of the same kind is used throughout.

## Tools that failed

If a tool raised an exception during recording, the frozen fixture stores its exception class name and message under `error` (redacted like a tool result), and `freezereplay check` re-raises it during replay. `@freezereplay.tool` records exceptions for you. With manual spans, for an exception to be recorded, it must either propagate out of the tool span's `with` block or, if caught inside the block, be recorded via `span.record_exception(exc)` with the span status explicitly set to `StatusCode.ERROR` (without `ERROR` status, or if the span also records a result, the call does not count as failed).

Built-in single-argument exceptions (such as `ValueError`) are re-raised with their original type so `except ValueError` works during replay. Custom exceptions, third-party library exceptions, and multi-argument built-ins (such as `UnicodeDecodeError`) are reconstructed as a `RuntimeError` subclass carrying the original class name, so catch `Exception` (or `RuntimeError`) when handling them. Note that `repr(exc)` and `exc.args` may differ from the live run, and exceptions from model calls are not recorded.

## Model calls that failed

A model call that raised an exception, such as a rate limit, is left out of the frozen run. An agent that tried again passes its check, because the check answers its first try. An agent that did something else after the failure fails its check, because replay cannot repeat the failure. Record it again without the failure.

## What is verified

Frozen recordings are plain JSON files. They have no digest or signature, so an edit to one can go unnoticed.

On load, FreezeReplay checks that every entry that a call or span names exists in the file. It refuses an entry that nothing uses, and a name that is written twice in one object, such as after a merge. It also validates structural consistency between the frozen `trace.roots` path tree and the recorded `llm_calls`/`tool_calls` lists (call count, order, tool names, and model names) and fails if they diverge.

This load-time check does not verify that messages, tool arguments, tool results, or token counts inside the fixture are unaltered. For example, a manual edit to a token count passes. Review changes to frozen recordings in Git, as you do for source code.

Every recording must contain at least one model or tool call span (`gen_ai.operation.name` set to `chat` or `execute_tool`); `freeze` and `check` refuse a recording without one, because a check against it would test nothing.
