"""Load a consumer agent from freezereplay.agent.yaml."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from freezereplay.files import InputError, TextLoader, read_yaml

AGENT_CONFIG_NAME = "freezereplay.agent.yaml"
AGENT_SCHEMA = "freezereplay.agent.v1"
REQUIRED_FIELDS = ("schema_version", "task_id", "entry_point", "callable")
PATH_FIELDS = ("frozen", "replay", "policy")


class AgentConfigError(RuntimeError):
    """Consumer agent config is missing, invalid, or cannot be loaded."""


class NoTaskError(AgentConfigError):
    """Nothing says which task to check."""

    def __init__(self, recording: Path | None = None) -> None:
        found = f" {recording} has no task id." if recording else ""
        super().__init__(
            f"no task to check.{found} Name one with --task, or give a recording with --frozen or an agent "
            f"config with --agent-config. A {AGENT_CONFIG_NAME} in this folder also works."
        )


class NoAgentError(AgentConfigError):
    """There is a recording, but no agent to test against it."""

    def __init__(self, task_id: str, other_config: Path | None = None, other_task: str | None = None) -> None:
        found = f" {other_config} is for task {other_task!r}." if other_config else ""
        super().__init__(
            f"no agent to test for task {task_id!r}.{found} Add {AGENT_CONFIG_NAME} to this folder, or name "
            "one with --agent-config. To replay the recording against itself, which tests no agent, "
            "use --self-replay."
        )


def discover_agent_config(explicit: Path | None = None) -> Path | None:
    """Return an explicit config path, or cwd freezereplay.agent.yaml when present."""
    if explicit is not None:
        path = Path(explicit)
        if not path.exists():
            raise AgentConfigError(f"agent config not found: {path}")
        return path
    replay = Path.cwd() / AGENT_CONFIG_NAME
    if replay.exists():
        return replay
    return None


def load_agent_config(path: Path) -> dict[str, Any]:
    """Read the config. Other keys are kept, and only the known ones must be one line of text."""
    try:
        payload = read_yaml(Path(path).read_text(encoding="utf-8"), TextLoader)
    except OSError as exc:
        raise AgentConfigError(f"cannot read agent config {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise AgentConfigError(f"cannot read agent config {path}: {exc}") from exc
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise AgentConfigError(f"agent config {path} must be a mapping")
    for key in (*REQUIRED_FIELDS, *PATH_FIELDS):
        value = payload.get(key, "")
        if not isinstance(value, str) or "\n" in value:
            raise AgentConfigError(f"agent config {path}: {key} must be one line of text")
    missing = [key for key in REQUIRED_FIELDS if not payload.get(key)]
    if missing:
        raise AgentConfigError(f"{path} is missing {', '.join(missing)}")
    if payload["schema_version"] != AGENT_SCHEMA:
        raise AgentConfigError(f"agent config {path}: expected {AGENT_SCHEMA}, got {payload['schema_version']!r}")
    return payload


def resolve_config_path(config_path: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(config_path).resolve().parent / path).resolve()


def load_consumer_callable(config_path: Path, config: dict[str, str]) -> Callable[..., str]:
    entry = resolve_config_path(config_path, config["entry_point"])
    if entry is None or not entry.exists():
        raise AgentConfigError(f"agent entry point not found: {config['entry_point']}")
    # The folder has to stay on sys.path. The agent may import its own modules later: inside the callable,
    # in a thread, or in an exit hook. ``python agent.py`` keeps the folder there too.
    module_dir = str(entry.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    # pickle and typing look the module up by name, so agents with the same file name need different names.
    module_name = f"freezereplay_consumer_{entry.stem}_{hashlib.sha256(os.fsencode(entry)).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, entry)
    if spec is None or spec.loader is None:
        raise AgentConfigError(f"cannot import agent entry point {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except SystemExit as exc:
        raise AgentConfigError(f"the agent called sys.exit while {entry.name} was loading") from exc
    agent_callable = getattr(module, config["callable"], None)
    if not callable(agent_callable):
        raise AgentConfigError(f"callable {config['callable']!r} was not found in {entry.name}")
    return agent_callable


def load_runner(
    config_path: Path | None = None,
) -> tuple[Callable[..., str] | None, dict[str, str] | None, Path | None]:
    """Return the agent callable, its config, and the config path, or None for each."""
    discovered = discover_agent_config(config_path)
    if discovered is None:
        return None, None, None
    config = load_agent_config(discovered)
    return load_consumer_callable(discovered, config), config, discovered


def recording_task_id(frozen_path: Path) -> str | None:
    """Task id stored on a run or frozen run."""
    from freezereplay.freeze import load_recording
    from freezereplay.replay import RecordingError

    try:
        recorded = load_recording(Path(frozen_path))
    except InputError as exc:
        raise RecordingError(str(exc)) from exc
    task_id = recorded.get("task_id") or (recorded.get("task") or {}).get("id")
    return str(task_id) if task_id else None


def resolve_task_id(
    explicit_task: str | None,
    frozen_path: Path | None,
    config: dict[str, str] | None,
    frozen_explicit: bool,
) -> str:
    """Prefer an explicit task, then an explicit recording, then the agent config.

    Raises NoTaskError when none of them names a task.
    """
    if explicit_task:
        return explicit_task
    if frozen_explicit and frozen_path is not None and Path(frozen_path).exists():
        recorded = recording_task_id(Path(frozen_path))
        if recorded:
            return recorded
    if config and config.get("task_id"):
        return str(config["task_id"])
    if frozen_path is None:
        raise NoTaskError()
    if not Path(frozen_path).exists():
        # Replay reports the missing file. Until then its name stands in for the task.
        return Path(frozen_path).stem
    recorded = recording_task_id(Path(frozen_path))
    if recorded:
        return recorded
    raise NoTaskError(frozen_path)


def agent_config_for_task(
    discovered: Path | None,
    config: dict[str, str] | None,
    task_id: str,
    explicit_agent: bool,
) -> Path | None:
    """Keep an agent config when it matches the task, or when the caller named it.

    A cwd freezereplay.agent.yaml for another task must not override an explicit recording.
    """
    if discovered is None or config is None:
        return None
    if config.get("task_id") == task_id or explicit_agent:
        return discovered
    return None
