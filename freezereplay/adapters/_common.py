"""Shared helpers for FreezeReplay SDK adapters and the ``@tool`` decorator."""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Mapping, Sequence
from typing import Any


def _to_plain(value: Any) -> Any:
    """Recursively convert SDK objects into JSON-serializable plain Python values without mutating inputs."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {(_to_plain(key) if not isinstance(key, str) else key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _to_plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(exclude_none=True)
        except TypeError:
            dumped = model_dump()
        return _to_plain(dumped)
    to_dict = getattr(value, "dict", None)
    if callable(to_dict):
        try:
            dumped = to_dict(exclude_none=True)
        except TypeError:
            dumped = to_dict()
        return _to_plain(dumped)
    if hasattr(value, "__dict__"):
        return {
            key: _to_plain(item) for key, item in vars(value).items() if not key.startswith("_") and item is not None
        }
    return value


def _is_async_callable(fn: Any) -> bool:
    """Return True if ``fn`` is an async callable (including wrapped functions, partials, and callable objects)."""
    target = fn
    seen: set[int] = set()
    while id(target) not in seen:
        seen.add(id(target))
        if isinstance(target, functools.partial):
            target = target.func
            continue
        unwrapped = inspect.unwrap(target)
        if unwrapped is not target:
            target = unwrapped
            continue
        if inspect.iscoroutinefunction(target):
            return True
        if (
            callable(target)
            and not inspect.isfunction(target)
            and not inspect.ismethod(target)
            and not inspect.isbuiltin(target)
        ):
            call = getattr(target, "__call__", None)  # noqa: B004 -- unwrapping __call__ to inspect coroutine status
            if call is not None and call is not target:
                target = call
                continue
        break
    return False


def _get_attr(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from either a mapping or an object attribute."""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _set_request_attrs(span: Any, kwargs: Mapping[str, Any], mapping: Sequence[tuple[str, str]]) -> None:
    """Set scalar primitive ``gen_ai.request.*`` attributes present in ``kwargs``."""
    for key, attr in mapping:
        val = kwargs.get(key)
        if val is not None and isinstance(val, (bool, int, float, str)):
            span.set_attribute(attr, val)


def _set_usage_attrs(span: Any, usage: Mapping[str, Any]) -> None:
    """Set token usage span attributes when present and non-null."""
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if input_tokens is not None:
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
    if output_tokens is not None:
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)


def _validated_output_messages(session: Any, fixture: dict[str, Any]) -> list[Any]:
    """Validate and return recorded ``output_messages``, calling ``session.fail`` on invalid data."""
    output = fixture.get("output_messages") or []
    if not output:
        session.fail("frozen-run miss: the recorded model call has no output")
    if isinstance(output, str):
        session.fail(
            "frozen-run miss: gen_ai.output.messages was recorded as text. "
            "Store it with freezereplay.attr_value and record again"
        )
    if not isinstance(output, list):
        session.fail("frozen-run miss: the recorded model output is not a list of messages")
    return output
