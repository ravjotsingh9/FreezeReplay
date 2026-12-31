"""Turn a run JSON tree into a frozen run."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from freezereplay.files import InputError, read_json
from freezereplay.path import CALL_LISTS, LLM, RESPONSE, call_kind, freeze_path, path_roots, walk_calls
from freezereplay.record import DEFAULT_OUT, NOT_RECORDED, decode_attribute
from freezereplay.record import SCHEMA_VERSION as RUN_SCHEMA
from freezereplay.redact import Redactor, Rules, write_checked
from freezereplay.stored_once import put_back, store_once
from freezereplay.tokens import OPERATIONS

# In a file of the second version, each message is stored once. The first version holds full calls. That is also
# what a frozen run looks like after it was loaded, whatever the version of its file.
FROZEN_SCHEMA = "freezereplay.frozen.v2"
FULL_SCHEMA = "freezereplay.frozen.v1"
DEFAULT_FROZEN_DIR = Path("frozen")


def frozen_path_for(task_id: str, directory: Path | None = None) -> Path:
    """Where a task's frozen run belongs. The task id may name a subfolder, but may not leave the folder."""
    name = Path(f"{task_id}.json")
    if name.anchor or ".." in name.parts:
        raise InputError(f"the task id {task_id!r} points outside the folder for frozen runs")
    return Path(directory or DEFAULT_FROZEN_DIR) / name


def load_run(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    version = payload.get("schema_version")
    if version != RUN_SCHEMA:
        raise InputError(f"{path}: expected {RUN_SCHEMA}, got {version!r}")
    return payload


def extract_frozen_run(run: dict[str, Any]) -> dict[str, Any]:
    """Return the frozen run of a run, with full calls. ``save_frozen_run`` writes it."""
    task = run.get("task")
    task_id = task.get("id") if isinstance(task, dict) else None
    if not task_id:
        raise InputError("the run has no task id")
    _require_values(run)
    llm_calls: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    roots = path_roots((run.get("trace") or {}).get("roots") or [])

    for span in walk_calls(roots):
        attrs = span["attributes"]
        if call_kind(span) == LLM:
            llm_calls.append(
                {
                    "index": len(llm_calls),
                    "model": attrs.get("gen_ai.request.model"),
                    "input_messages": decode_attribute(span, "gen_ai.input.messages"),
                    "output_messages": decode_attribute(span, "gen_ai.output.messages"),
                    "usage": {
                        "input_tokens": attrs.get("gen_ai.usage.input_tokens"),
                        "output_tokens": attrs.get("gen_ai.usage.output_tokens"),
                    },
                    **({"response": decode_attribute(span, RESPONSE)} if RESPONSE in attrs else {}),
                }
            )
        else:
            tool_calls.append(
                {
                    "index": len(tool_calls),
                    "name": attrs.get("gen_ai.tool.name"),
                    "arguments": decode_attribute(span, "gen_ai.tool.call.arguments"),
                    "result": decode_attribute(span, "gen_ai.tool.call.result"),
                    **({"error": span["error"]} if span.get("error") is not None else {}),
                }
            )

    frozen = {
        "schema_version": FULL_SCHEMA,
        "task_id": task_id,
        "task": task,
        "final_answer": run.get("final_answer"),
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "trace": {"roots": freeze_path(roots)},
    }
    _require_calls(frozen)
    return frozen


def _require_values(run: dict[str, Any]) -> None:
    """Refuse a recording with a call that could not be stored in full. Replay would answer it wrongly."""
    for span in walk_calls((run.get("trace") or {}).get("roots") or []):
        reason = span["attributes"].get(NOT_RECORDED)
        if reason:
            advice = (
                ""
                if call_kind(span) == LLM
                else (". Use text, numbers, lists, and objects with text keys for a tool's arguments and result")
            )
            raise InputError(f"{span.get('name')} cannot be recorded ({reason}){advice}")


def _require_calls(frozen: dict[str, Any]) -> None:
    """Refuse a recording with no calls. A check against it would test nothing."""
    if not any(frozen.get(field) for field in CALL_LISTS.values()):
        raise InputError(
            "the recording has no model or tool calls. FreezeReplay needs spans with "
            f"gen_ai.operation.name set to {' or '.join(OPERATIONS)}"
        )


def load_recording(path: Path) -> dict[str, Any]:
    """Load a frozen run with full calls, or freeze a run into one without rewriting the source."""
    payload = read_json(path)
    version = payload.get("schema_version")
    if version == RUN_SCHEMA:
        return extract_frozen_run(payload)
    if version not in (FROZEN_SCHEMA, FULL_SCHEMA):
        raise InputError(f"{path}: expected {FROZEN_SCHEMA} or {RUN_SCHEMA}, got {version!r}")
    _require_calls(payload)
    if version == FULL_SCHEMA:
        return payload
    try:
        return put_back(payload, FULL_SCHEMA)
    except InputError as exc:
        raise InputError(f"{path} is broken: {exc}") from exc


def save_frozen_run(path: Path, frozen: dict[str, Any], rules: Rules) -> Path:
    """Write a redacted frozen run with full calls to a file that holds each message once."""
    return write_checked(path, frozen, rules, partial(store_once, schema_version=FROZEN_SCHEMA))


def write_frozen_run(
    run_path: Path = DEFAULT_OUT,
    out_dir: Path | None = None,
    rules: Rules | None = None,
    out_path: Path | None = None,
) -> Path:
    """Freeze a run after applying the current redaction rules."""
    redactor = Redactor(rules)
    frozen = extract_frozen_run(redactor.redact_run(load_run(run_path)))
    path = Path(out_path) if out_path is not None else frozen_path_for(frozen["task_id"], out_dir)
    return save_frozen_run(path, frozen, redactor.rules)
