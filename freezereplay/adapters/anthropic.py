"""FreezeReplay adapter for Anthropic clients.

No ``anthropic`` package import is required.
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
    ("max_tokens", "gen_ai.request.max_tokens"),
    ("temperature", "gen_ai.request.temperature"),
    ("top_p", "gen_ai.request.top_p"),
    ("top_k", "gen_ai.request.top_k"),
)


class _TextBlock:
    def __init__(self, text: str, type: str = "text") -> None:
        self.type = type
        self.text = text

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type, "text": self.text}
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _ToolUseBlock:
    def __init__(self, id: str, name: str, input: Any, type: str = "tool_use") -> None:
        self.type = type
        self.id = id
        self.name = name
        self.input = input

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type, "id": self.id, "name": self.name, "input": self.input}
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _GenericBlock:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = dict(data)
        for key, val in data.items():
            if not key.startswith("_"):
                setattr(self, key, val)

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        return {k: v for k, v in self._data.items() if v is not None} if exclude_none else dict(self._data)


class _AnthropicUsage:
    def __init__(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _AnthropicMessage:
    def __init__(
        self,
        id: str,
        model: str,
        role: str,
        content: list[Any],
        stop_reason: str,
        usage: _AnthropicUsage | None = None,
        type: str = "message",
    ) -> None:
        self.id = id
        self.type = type
        self.role = role
        self.model = model
        self.content = content
        self.stop_reason = stop_reason
        self.usage = usage

    def model_dump(self, *, exclude_none: bool = True, **_: Any) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "role": self.role,
            "model": self.model,
            "content": [block.model_dump(exclude_none=exclude_none) for block in self.content],
            "stop_reason": self.stop_reason,
            "usage": self.usage.model_dump(exclude_none=exclude_none) if self.usage is not None else None,
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


def _extract_output_messages(response: Any) -> list[dict[str, Any]]:
    role = _get_attr(response, "role") or "assistant"
    raw_content = _get_attr(response, "content") or []
    blocks = [_to_plain(block) for block in raw_content]
    return [{"role": role, "content": blocks}]


def _extract_usage(response: Any) -> dict[str, Any]:
    usage = _get_attr(response, "usage")
    if usage is None:
        return {}
    return {
        "input_tokens": _get_attr(usage, "input_tokens"),
        "output_tokens": _get_attr(usage, "output_tokens"),
    }


def _build_block(raw: Any) -> Any:
    if isinstance(raw, str):
        return _TextBlock(text=raw)
    if isinstance(raw, dict):
        block_type = raw.get("type")
        if block_type == "text":
            return _TextBlock(text=raw.get("text", ""), type="text")
        if block_type == "tool_use":
            return _ToolUseBlock(
                id=raw.get("id", ""),
                name=raw.get("name", ""),
                input=raw.get("input"),
                type="tool_use",
            )
        return _GenericBlock(raw)
    plain = _to_plain(raw)
    if isinstance(plain, dict):
        return _build_block(plain)
    return _TextBlock(text=str(plain))


def _build_message(model: str, output_messages: list[Any], usage: dict[str, Any]) -> _AnthropicMessage:
    first = output_messages[0]
    role = _get_attr(first, "role") or "assistant"
    raw_content = _get_attr(first, "content")
    if isinstance(raw_content, str):
        blocks = [_TextBlock(text=raw_content)]
    elif isinstance(raw_content, list):
        blocks = [_build_block(item) for item in raw_content]
    elif raw_content is None:
        blocks = []
    else:
        blocks = [_build_block(raw_content)]

    has_tool_use = any(getattr(block, "type", None) == "tool_use" for block in blocks)
    stop_reason = "tool_use" if has_tool_use else "end_turn"

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    usage_obj: _AnthropicUsage | None = None
    if input_tokens is not None or output_tokens is not None:
        usage_obj = _AnthropicUsage(input_tokens=input_tokens, output_tokens=output_tokens)

    return _AnthropicMessage(
        id="msg_freezereplay",
        model=model,
        role=role,
        content=blocks,
        stop_reason=stop_reason,
        usage=usage_obj,
    )


def _prepare_span_attrs(provider: str, model: str, messages: Any, kwargs: dict[str, Any]) -> None:
    span = trace.get_current_span()
    span.set_attribute("gen_ai.operation.name", "chat")
    span.set_attribute("gen_ai.provider.name", provider)
    span.set_attribute("gen_ai.request.model", model)
    span.set_attribute("gen_ai.input.messages", attr_value(messages))
    system = kwargs.get("system")
    if system is not None:
        span.set_attribute("gen_ai.system_instructions", attr_value(_to_plain(system)))
    tools = kwargs.get("tools")
    if tools is not None:
        span.set_attribute("gen_ai.tool.definitions", attr_value(_to_plain(tools)))
    _set_request_attrs(span, kwargs, _REQUEST_SETTINGS)


def _replay_message(session: Any, span: Any, model: str, messages: Any) -> _AnthropicMessage:
    fixture = session.serve(LLM, {"model": model, "input_messages": messages})
    output_messages = _validated_output_messages(session, fixture)
    usage = fixture.get("usage") or {}
    span.set_attribute("gen_ai.output.messages", attr_value(output_messages))
    _set_usage_attrs(span, usage)
    return _build_message(model, output_messages, usage)


class _MessagesProxy:
    def __init__(self, messages: Any, *, provider: str, is_async: bool | None) -> None:
        self._messages = messages
        self._provider = provider
        orig_create = messages.create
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
            tracer = trace.get_tracer("freezereplay.anthropic")
            with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT) as span:
                _prepare_span_attrs(provider, model, messages, kwargs)
                session = active_session()
                if session is not None:
                    return _replay_message(session, span, model, messages)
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
            tracer = trace.get_tracer("freezereplay.anthropic")
            with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT) as span:
                _prepare_span_attrs(provider, model, messages, kwargs)
                session = active_session()
                if session is not None:
                    return _replay_message(session, span, model, messages)
                response = await orig_create(**kwargs)
                output_messages = _extract_output_messages(response)
                usage = _extract_usage(response)
                span.set_attribute("gen_ai.output.messages", attr_value(output_messages))
                _set_usage_attrs(span, usage)
                return response

        return create

    def __getattr__(self, name: str) -> Any:
        return getattr(self._messages, name)


class _ClientProxy:
    def __init__(self, client: Any, *, provider: str, is_async: bool | None) -> None:
        self._client = client
        self._messages = _MessagesProxy(client.messages, provider=provider, is_async=is_async)

    @property
    def messages(self) -> _MessagesProxy:
        return self._messages

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def wrap(client: Any, *, provider: str = "anthropic", is_async: bool | None = None) -> Any:
    """Wrap a sync or async Anthropic client to record and replay ``messages.create`` calls."""
    return _ClientProxy(client, provider=provider, is_async=is_async)
