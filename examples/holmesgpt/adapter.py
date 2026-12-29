"""FreezeReplay adapter for the open-source HolmesGPT SRE agent.

Provides ``FreezeReplayLLM`` (a ``DefaultLLM`` subclass) and
``FreezeReplayToolCallingLLM`` (a ``ToolCallingLLM`` subclass) so HolmesGPT can
record live runs with OpenTelemetry GenAI spans and replay them completely
offline via ``freezereplay check`` without modifying upstream HolmesGPT.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import copy
import json
import os
import threading
import time
import types
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

from holmes.core import tool_calling_llm as _holmes_tool_calling_llm
from holmes.core.llm import DefaultLLM
from holmes.core.tool_calling_llm import LLMResult, ToolCallingLLM
from holmes.core.tools import StructuredToolResult
from litellm.types.utils import Choices, Message, ModelResponse, Usage
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import SpanKind

from freezereplay import attr_value
from freezereplay.replay import ReplaySession, active_session, use_session

_TRACER_NAME = "freezereplay.holmesgpt"
_PLACEHOLDER_KEY = "replay-placeholder"
_INTERNAL_MESSAGE_FIELDS = frozenset({"token_count"})
_CONCURRENT_PATCH_LOCK = threading.RLock()
_RATE_LIMITER_LOCK = threading.Lock()
_RATE_LIMITERS: dict[tuple[str, int], SlidingWindowRateLimiter] = {}


class SlidingWindowRateLimiter:
    """Thread-safe rolling-window rate limiter (e.g. max 10 requests per 60 seconds)."""

    def __init__(
        self,
        max_requests: int,
        period_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if period_seconds <= 0:
            raise ValueError("period_seconds must be positive")
        self.max_requests = max_requests
        self.period_seconds = period_seconds
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                cutoff = now - self.period_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    return
                wait_seconds = self.period_seconds - (now - self._timestamps[0])
            if wait_seconds > 0:
                self._sleeper(wait_seconds)


def _get_rate_limiter(key: str, max_requests_per_minute: int) -> SlidingWindowRateLimiter:
    cache_key = (key, max_requests_per_minute)
    with _RATE_LIMITER_LOCK:
        limiter = _RATE_LIMITERS.get(cache_key)
        if limiter is None:
            limiter = SlidingWindowRateLimiter(max_requests=max_requests_per_minute, period_seconds=60.0)
            _RATE_LIMITERS[cache_key] = limiter
        return limiter


class _DeterministicThreadPoolExecutor(concurrent.futures.ThreadPoolExecutor):
    """Single-worker executor that preserves submission order and propagates contextvars."""

    def __init__(self, max_workers: int | None = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(1, *args, **kwargs)

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
        ctx = contextvars.copy_context()
        return super().submit(ctx.run, fn, *args, **kwargs)


def _deterministic_as_completed(fs: Any, timeout: float | None = None) -> Any:
    """Yield futures in submission order instead of completion order."""
    for future in list(fs):
        concurrent.futures.wait([future], timeout=timeout)
        yield future


_DETERMINISTIC_CONCURRENT = types.SimpleNamespace(
    futures=types.SimpleNamespace(
        ThreadPoolExecutor=_DeterministicThreadPoolExecutor,
        as_completed=_deterministic_as_completed,
    )
)

_PROVIDER_KEY_ENV = {
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def _default_api_key(provider: str, model: str) -> str:
    env_names = _PROVIDER_KEY_ENV.get(provider.lower(), ())
    if not env_names and "/" in model:
        env_names = _PROVIDER_KEY_ENV.get(model.split("/", 1)[0].lower(), ())
    for name in env_names:
        val = os.environ.get(name)
        if val:
            return val
    return _PLACEHOLDER_KEY


def _to_plain(value: Any) -> Any:
    """Convert Pydantic / nested Python objects into plain JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _to_plain(model_dump(exclude_none=True))
    return json.loads(json.dumps(value, default=str))


def _sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        plain = _to_plain(msg)
        if isinstance(plain, dict):
            cleaned.append({k: v for k, v in plain.items() if k not in _INTERNAL_MESSAGE_FIELDS})
        else:
            cleaned.append(plain)
    return cleaned


def _dump_response_message(response: Any) -> dict[str, Any]:
    msg = response.choices[0].message
    if hasattr(msg, "model_dump"):
        dumped = msg.model_dump(exclude_defaults=True, exclude_unset=True, exclude_none=True)
    else:
        dumped = _to_plain(msg)
    dumped = _to_plain(dumped)
    dumped.setdefault("role", "assistant")
    return dumped


def _extract_usage(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    return {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
    }


def _set_usage_attrs(span: Any, usage: dict[str, Any]) -> None:
    if usage.get("input_tokens") is not None:
        span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
    if usage.get("output_tokens") is not None:
        span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])


def _build_model_response(model: str, output_message: dict[str, Any], usage: dict[str, Any]) -> ModelResponse:
    msg_dict = copy.deepcopy(output_message)
    msg_dict.setdefault("role", "assistant")
    message = Message(**msg_dict)
    finish_reason = "tool_calls" if getattr(message, "tool_calls", None) else "stop"

    in_tokens = usage.get("input_tokens")
    out_tokens = usage.get("output_tokens")
    usage_obj: Usage | None = None
    if in_tokens is not None or out_tokens is not None:
        total = in_tokens + out_tokens if isinstance(in_tokens, int) and isinstance(out_tokens, int) else None
        usage_obj = Usage(prompt_tokens=in_tokens, completion_tokens=out_tokens, total_tokens=total)

    return ModelResponse(
        id="chatcmpl-freezereplay",
        model=model,
        choices=[Choices(index=0, message=message, finish_reason=finish_reason)],
        usage=usage_obj,
    )


class FreezeReplayLLM(DefaultLLM):
    """HolmesGPT ``DefaultLLM`` wrapper that records and replays LLM completions."""

    def __init__(
        self,
        model: str,
        *,
        provider: str = "google",
        api_key: str | None = None,
        max_requests_per_minute: int | None = 10,
        **kwargs: Any,
    ) -> None:
        self._fr_provider = provider
        self._fr_rate_limiter = (
            _get_rate_limiter(f"{provider}:{model}", max_requests_per_minute)
            if max_requests_per_minute is not None and max_requests_per_minute > 0
            else None
        )
        resolved_key = api_key if api_key is not None else _default_api_key(provider, model)
        super().__init__(model=model, api_key=resolved_key, **kwargs)

    def completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | type[Any] | None = None,
        temperature: float | None = None,
        drop_params: bool | None = None,
        stream: bool | None = None,
    ) -> Any:
        clean_messages = _sanitize_messages(messages)
        tracer = trace.get_tracer(_TRACER_NAME)
        with tracer.start_as_current_span(f"chat {self.model}", kind=SpanKind.CLIENT) as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.provider.name", self._fr_provider)
            span.set_attribute("gen_ai.request.model", self.model)
            span.set_attribute("gen_ai.input.messages", attr_value(clean_messages))
            if tools:
                span.set_attribute("gen_ai.tool.definitions", attr_value(_to_plain(tools)))
            if temperature is not None and isinstance(temperature, (bool, int, float, str)):
                span.set_attribute("gen_ai.request.temperature", temperature)

            session = active_session()
            if session is not None:
                fixture = session.serve("llm", {"model": self.model, "input_messages": clean_messages})
                output_messages = fixture.get("output_messages") or []
                if not output_messages or not isinstance(output_messages, list):
                    session.fail("frozen-run miss: the recorded model call has no valid output_messages")
                usage = fixture.get("usage") or {}
                span.set_attribute("gen_ai.output.messages", attr_value(output_messages))
                _set_usage_attrs(span, usage)
                return _build_model_response(self.model, output_messages[0], usage)

            if self.api_key == _PLACEHOLDER_KEY:
                raise RuntimeError(
                    f"No API key found for provider {self._fr_provider!r} (model {self.model!r}). "
                    "Export GEMINI_API_KEY (or pass api_key=...) before recording a live run."
                )

            if self._fr_rate_limiter is not None:
                self._fr_rate_limiter.acquire()

            response = super().completion(
                messages=messages,
                tools=copy.deepcopy(tools) if tools is not None else None,
                tool_choice=tool_choice,
                response_format=response_format,
                temperature=temperature,
                drop_params=drop_params,
                stream=stream,
            )
            output_messages = [_dump_response_message(response)]
            usage = _extract_usage(response)
            span.set_attribute("gen_ai.output.messages", attr_value(output_messages))
            _set_usage_attrs(span, usage)
            return response


class FreezeReplayToolCallingLLM(ToolCallingLLM):
    """HolmesGPT ``ToolCallingLLM`` wrapper that records and replays tool calls.

    Runs tool calls one at a time, in the order the model asked for them, in place
    of HolmesGPT's parallel ``ThreadPoolExecutor``. Passes the OpenTelemetry context
    and the active replay session into the worker thread.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._fr_session: ReplaySession | None = None
        self._fr_otel_ctx: Any = None

    def call(self, *args: Any, **kwargs: Any) -> LLMResult:
        prev_session = self._fr_session
        prev_otel_ctx = self._fr_otel_ctx
        self._fr_session = active_session()
        self._fr_otel_ctx = otel_context.get_current()
        with _CONCURRENT_PATCH_LOCK:
            orig_concurrent = _holmes_tool_calling_llm.concurrent
            _holmes_tool_calling_llm.concurrent = _DETERMINISTIC_CONCURRENT
            try:
                return super().call(*args, **kwargs)
            finally:
                _holmes_tool_calling_llm.concurrent = orig_concurrent
                self._fr_session = prev_session
                self._fr_otel_ctx = prev_otel_ctx

    def _directly_invoke_tool_call(
        self,
        tool_name: str,
        tool_params: dict[str, Any],
        user_approved: bool,
        tool_call_id: str,
        tool_number: int | None = None,
        session_approved_prefixes: list[str] | None = None,
        request_context: dict[str, Any] | None = None,
    ) -> StructuredToolResult:
        otel_token = otel_context.attach(self._fr_otel_ctx) if self._fr_otel_ctx is not None else None
        session_ctx = (
            use_session(self._fr_session)
            if active_session() is None and self._fr_session is not None
            else nullcontext()
        )
        try:
            with session_ctx:
                clean_params = _to_plain(tool_params)
                tracer = trace.get_tracer(_TRACER_NAME)
                with tracer.start_as_current_span(f"execute_tool {tool_name}", kind=SpanKind.INTERNAL) as span:
                    span.set_attribute("gen_ai.operation.name", "execute_tool")
                    span.set_attribute("gen_ai.tool.name", tool_name)
                    span.set_attribute("gen_ai.tool.call.id", tool_call_id)
                    span.set_attribute("gen_ai.tool.call.arguments", attr_value(clean_params))

                    session = active_session()
                    if session is not None:
                        recorded = session.serve_tool(tool_name, clean_params)
                        span.set_attribute("gen_ai.tool.call.result", attr_value(recorded))
                        return StructuredToolResult.model_validate(recorded)

                    result = super()._directly_invoke_tool_call(
                        tool_name=tool_name,
                        tool_params=tool_params,
                        user_approved=user_approved,
                        tool_call_id=tool_call_id,
                        tool_number=tool_number,
                        session_approved_prefixes=session_approved_prefixes,
                        request_context=request_context,
                    )
                    serialized = result.model_dump(mode="json", exclude={"elapsed_seconds"})
                    span.set_attribute("gen_ai.tool.call.result", attr_value(serialized))
                    return result
        finally:
            if otel_token is not None:
                otel_context.detach(otel_token)
