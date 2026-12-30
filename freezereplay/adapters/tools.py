"""Decorators for recording and replaying local Python agents and tool functions."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from freezereplay.adapters._common import _is_async_callable, _to_plain
from freezereplay.record import NOT_RECORDED, attr_value
from freezereplay.replay import active_session

F = TypeVar("F", bound=Callable[..., Any])


def _bind_arguments(sig: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def _record_value(span: Any, key: str, value: Any) -> Any:
    """Store a tool's arguments or result on its span, and return them as plain values.

    This never raises, because a tool has to work the same with FreezeReplay as without it. A value that
    cannot be stored is noted on the span, and ``freeze`` refuses the recording.
    """
    try:
        plain = _to_plain(value)
    except Exception as exc:  # From the value's own code. Its message could hold anything, so leave it out.
        span.set_attribute(NOT_RECORDED, f"{key.rpartition('.')[2]}: {type(exc).__name__}")
        return value
    try:
        span.set_attribute(key, attr_value(plain))
    except (TypeError, ValueError, RecursionError) as exc:
        span.set_attribute(NOT_RECORDED, f"{key.rpartition('.')[2]}: {exc}")
    return plain


def _replay_tool(session: Any, span: Any, tool_name: str, arguments: dict[str, Any]) -> Any:
    result = session.serve_tool(tool_name, arguments)
    span.set_attribute("gen_ai.tool.call.result", attr_value(result))
    return result


def _wrap_tool(func: F, tool_name: str) -> F:
    sig = inspect.signature(func)
    if _is_async_callable(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            arguments = _bind_arguments(sig, args, kwargs)
            tracer = trace.get_tracer("freezereplay.tools")
            with tracer.start_as_current_span(f"execute_tool {tool_name}", kind=SpanKind.INTERNAL) as span:
                span.set_attribute("gen_ai.operation.name", "execute_tool")
                span.set_attribute("gen_ai.tool.name", tool_name)
                recorded = _record_value(span, "gen_ai.tool.call.arguments", arguments)
                session = active_session()
                if session is not None:
                    return _replay_tool(session, span, tool_name, recorded)
                result = await func(*args, **kwargs)
                _record_value(span, "gen_ai.tool.call.result", result)
                return result

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        arguments = _bind_arguments(sig, args, kwargs)
        tracer = trace.get_tracer("freezereplay.tools")
        with tracer.start_as_current_span(f"execute_tool {tool_name}", kind=SpanKind.INTERNAL) as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", tool_name)
            recorded = _record_value(span, "gen_ai.tool.call.arguments", arguments)
            session = active_session()
            if session is not None:
                return _replay_tool(session, span, tool_name, recorded)
            result = func(*args, **kwargs)
            _record_value(span, "gen_ai.tool.call.result", result)
            return result

    return sync_wrapper  # type: ignore[return-value]


def tool(func: F | None = None, *, name: str | None = None) -> Any:
    """Decorate a sync or async tool function so FreezeReplay records and replays its calls.

    Supports both ``@freezereplay.tool`` and ``@freezereplay.tool(name="custom_name")``.
    """

    def decorator(fn: F) -> F:
        tool_name = name if name is not None else getattr(fn, "__name__", "tool")
        return _wrap_tool(fn, tool_name)

    if func is not None:
        return decorator(func)
    return decorator


def _set_agent_attrs(span: Any, agent_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    span.set_attribute("gen_ai.operation.name", "invoke_agent")
    span.set_attribute("gen_ai.agent.name", agent_name)
    task = args[0] if args else kwargs.get("task")
    if isinstance(task, dict):
        task_id = task.get("id")
        if task_id is not None and isinstance(task_id, (bool, int, float, str)):
            span.set_attribute("freezereplay.task.id", task_id)
        prompt = task.get("prompt")
        if isinstance(prompt, str):
            span.set_attribute("freezereplay.task.prompt", prompt)


def _wrap_agent(func: F, agent_name: str) -> F:
    if _is_async_callable(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = trace.get_tracer("freezereplay.agent")
            with tracer.start_as_current_span(f"invoke_agent {agent_name}", kind=SpanKind.INTERNAL) as span:
                _set_agent_attrs(span, agent_name, args, kwargs)
                result = await func(*args, **kwargs)
                if isinstance(result, str):
                    span.set_attribute("freezereplay.final_answer", result)
                return result

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        tracer = trace.get_tracer("freezereplay.agent")
        with tracer.start_as_current_span(f"invoke_agent {agent_name}", kind=SpanKind.INTERNAL) as span:
            _set_agent_attrs(span, agent_name, args, kwargs)
            result = func(*args, **kwargs)
            if isinstance(result, str):
                span.set_attribute("freezereplay.final_answer", result)
            return result

    return sync_wrapper  # type: ignore[return-value]


def agent(func: F | str | None = None, *, name: str | None = None) -> Any:
    """Decorate a sync or async agent function to wrap its execution in an ``invoke_agent`` span.

    Supports ``@freezereplay.agent``, ``@freezereplay.agent("name")``, and ``@freezereplay.agent(name="name")``.
    """
    if isinstance(func, str):
        if name is not None:
            raise TypeError("cannot specify agent name both positionally and as keyword")
        name = func
        func = None

    def decorator(fn: F) -> F:
        agent_name = name if name is not None else getattr(fn, "__name__", "agent")
        return _wrap_agent(fn, agent_name)

    if func is not None:
        return decorator(func)
    return decorator
