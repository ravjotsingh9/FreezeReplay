"""FreezeReplay adapter for OpenAI and OpenAI-compatible clients.

No ``openai`` package import is required.
"""

from __future__ import annotations

from typing import Any

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from freezereplay.adapters._common import (
    _get_attr,
    _is_async_callable,
    _set_request_attrs,
    _set_usage_attrs,
    _to_plain,
    _validated_output_messages,
)
from freezereplay.path import LLM
from freezereplay.record import attr_value
from freezereplay.replay import active_session

_REQUEST_SETTINGS = (
    ("temperature", "gen_ai.request.temperature"),
    ("top_p", "gen_ai.request.top_p"),
    ("seed", "gen_ai.request.seed"),
)


class _Function:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "arguments": self.arguments}
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _ToolCall:
    def __init__(self, id: str | None, function: _Function, type: str = "function") -> None:
        self.id = id
        self.type = type
        self.function = function

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(exclude_none=exclude_none),
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _ChatMessage:
    def __init__(
        self,
        role: str,
        content: Any = None,
        tool_calls: list[_ToolCall] | None = None,
    ) -> None:
        self.role = role
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls is not None or not exclude_none:
            data["tool_calls"] = (
                [tc.model_dump(exclude_none=exclude_none) for tc in self.tool_calls]
                if self.tool_calls is not None
                else None
            )
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _Choice:
    def __init__(self, index: int, message: _ChatMessage, finish_reason: str) -> None:
        self.index = index
        self.message = message
        self.finish_reason = finish_reason

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {
            "index": self.index,
            "message": self.message.model_dump(exclude_none=exclude_none),
            "finish_reason": self.finish_reason,
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _CompletionUsage:
    def __init__(
        self,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        total_tokens: int | None,
    ) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _ChatCompletion:
    def __init__(
        self,
        id: str,
        model: str,
        choices: list[_Choice],
        usage: _CompletionUsage | None = None,
        object: str = "chat.completion",
    ) -> None:
        self.id = id
        self.object = object
        self.model = model
        self.choices = choices
        self.usage = usage

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "object": self.object,
            "model": self.model,
            "choices": [choice.model_dump(exclude_none=exclude_none) for choice in self.choices],
            "usage": self.usage.model_dump(exclude_none=exclude_none) if self.usage is not None else None,
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


def _extract_output_messages(response: Any) -> list[dict[str, Any]]:
    choices = _get_attr(response, "choices") or []
    messages: list[dict[str, Any]] = []
    for choice in choices:
        msg = _get_attr(choice, "message")
        if msg is None:
            continue
        entry: dict[str, Any] = {
            "role": _get_attr(msg, "role") or "assistant",
            "content": _get_attr(msg, "content"),
        }
        raw_tool_calls = _get_attr(msg, "tool_calls")
        if raw_tool_calls is not None:
            tool_calls: list[dict[str, Any]] = []
            for tc in raw_tool_calls:
                fn = _get_attr(tc, "function")
                tool_calls.append(
                    {
                        "id": _get_attr(tc, "id"),
                        "type": _get_attr(tc, "type") or "function",
                        "function": {
                            "name": _get_attr(fn, "name") if fn is not None else None,
                            "arguments": _get_attr(fn, "arguments") if fn is not None else None,
                        },
                    }
                )
            entry["tool_calls"] = tool_calls
        messages.append(entry)
    return messages


def _extract_usage(response: Any) -> dict[str, Any]:
    usage = _get_attr(response, "usage")
    if usage is None:
        return {}
    return {
        "input_tokens": _get_attr(usage, "prompt_tokens"),
        "output_tokens": _get_attr(usage, "completion_tokens"),
    }


def _build_chat_completion(model: str, output_messages: list[Any], usage: dict[str, Any]) -> _ChatCompletion:
    choices: list[_Choice] = []
    for index, raw_msg in enumerate(output_messages):
        raw_tool_calls = _get_attr(raw_msg, "tool_calls")
        tool_calls: list[_ToolCall] | None = None
        if raw_tool_calls is not None:
            tool_calls = []
            for tc in raw_tool_calls:
                fn = _get_attr(tc, "function")
                fn_obj = _Function(
                    name=_get_attr(fn, "name") if fn is not None else "",
                    arguments=_get_attr(fn, "arguments") if fn is not None else "",
                )
                tool_calls.append(
                    _ToolCall(
                        id=_get_attr(tc, "id"),
                        type=_get_attr(tc, "type") or "function",
                        function=fn_obj,
                    )
                )
        message = _ChatMessage(
            role=_get_attr(raw_msg, "role") or "assistant",
            content=_get_attr(raw_msg, "content"),
            tool_calls=tool_calls,
        )
        finish_reason = "tool_calls" if tool_calls else "stop"
        choices.append(_Choice(index=index, message=message, finish_reason=finish_reason))

    prompt_tokens = usage.get("input_tokens")
    completion_tokens = usage.get("output_tokens")
    usage_obj: _CompletionUsage | None = None
    if prompt_tokens is not None or completion_tokens is not None:
        total = (
            prompt_tokens + completion_tokens
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
            else None
        )
        usage_obj = _CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
        )
    return _ChatCompletion(
        id="chatcmpl-freezereplay",
        model=model,
        choices=choices,
        usage=usage_obj,
    )


def _prepare_span_attrs(provider: str, model: str, messages: Any, kwargs: dict[str, Any]) -> None:
    span = trace.get_current_span()
    span.set_attribute("gen_ai.operation.name", "chat")
    span.set_attribute("gen_ai.provider.name", provider)
    span.set_attribute("gen_ai.request.model", model)
    span.set_attribute("gen_ai.input.messages", attr_value(messages))
    tools = kwargs.get("tools")
    if tools is not None:
        span.set_attribute("gen_ai.tool.definitions", attr_value(_to_plain(tools)))
    _set_request_attrs(span, kwargs, _REQUEST_SETTINGS)
    max_tokens = kwargs.get("max_tokens")
    if max_tokens is None:
        max_tokens = kwargs.get("max_completion_tokens")
    if max_tokens is not None and isinstance(max_tokens, (bool, int, float, str)):
        span.set_attribute("gen_ai.request.max_tokens", max_tokens)


def _replay_completion(session: Any, span: Any, model: str, messages: Any) -> _ChatCompletion:
    fixture = session.serve(LLM, {"model": model, "input_messages": messages})
    output_messages = _validated_output_messages(session, fixture)
    usage = fixture.get("usage") or {}
    span.set_attribute("gen_ai.output.messages", attr_value(output_messages))
    _set_usage_attrs(span, usage)
    return _build_chat_completion(model, output_messages, usage)


class _CompletionsProxy:
    def __init__(self, completions: Any, *, provider: str, is_async: bool | None) -> None:
        self._completions = completions
        self._provider = provider
        orig_create = completions.create
        use_async = _is_async_callable(orig_create) if is_async is None else bool(is_async)
        if use_async:
            self.create = self._make_async_create(orig_create)
        else:
            self.create = self._make_sync_create(orig_create)

    def _make_sync_create(self, orig_create: Any) -> Any:
        provider = self._provider

        def create(**kwargs: Any) -> Any:
            model = kwargs.get("model") or ""
            messages = _to_plain(kwargs.get("messages") or [])
            tracer = trace.get_tracer("freezereplay.openai")
            with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT) as span:
                _prepare_span_attrs(provider, model, messages, kwargs)
                session = active_session()
                if session is not None:
                    return _replay_completion(session, span, model, messages)
                response = orig_create(**kwargs)
                output_messages = _extract_output_messages(response)
                usage = _extract_usage(response)
                span.set_attribute("gen_ai.output.messages", attr_value(output_messages))
                _set_usage_attrs(span, usage)
                return response

        return create

    def _make_async_create(self, orig_create: Any) -> Any:
        provider = self._provider

        async def create(**kwargs: Any) -> Any:
            model = kwargs.get("model") or ""
            messages = _to_plain(kwargs.get("messages") or [])
            tracer = trace.get_tracer("freezereplay.openai")
            with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT) as span:
                _prepare_span_attrs(provider, model, messages, kwargs)
                session = active_session()
                if session is not None:
                    return _replay_completion(session, span, model, messages)
                response = await orig_create(**kwargs)
                output_messages = _extract_output_messages(response)
                usage = _extract_usage(response)
                span.set_attribute("gen_ai.output.messages", attr_value(output_messages))
                _set_usage_attrs(span, usage)
                return response

        return create

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


class _ChatProxy:
    def __init__(self, chat: Any, *, provider: str, is_async: bool | None) -> None:
        self._chat = chat
        self._completions = _CompletionsProxy(chat.completions, provider=provider, is_async=is_async)

    @property
    def completions(self) -> _CompletionsProxy:
        return self._completions

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chat, name)


class _ClientProxy:
    def __init__(self, client: Any, *, provider: str, is_async: bool | None) -> None:
        self._client = client
        self._chat = _ChatProxy(client.chat, provider=provider, is_async=is_async)

    @property
    def chat(self) -> _ChatProxy:
        return self._chat

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def wrap(client: Any, *, provider: str = "openai", is_async: bool | None = None) -> Any:
    """Wrap a sync or async OpenAI-compatible client to record and replay ``chat.completions.create`` calls."""
    return _ClientProxy(client, provider=provider, is_async=is_async)
