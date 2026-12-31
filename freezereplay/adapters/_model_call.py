"""What the model adapters share: the span of one model call, and how it is recorded and replayed."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, NoReturn

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from freezereplay.adapters._common import (
    _get_attr,
    _is_async_callable,
    _set_usage_attrs,
    _to_plain,
    _validated_output_messages,
)
from freezereplay.path import LLM, REQUEST_PREFIX, RESPONSE
from freezereplay.record import NOT_RECORDED, attr_value
from freezereplay.replay import ReplaySession, active_session

# An argument that no list has could still hold a credential. ``max_tokens`` and ``prompt_cache_key`` do not.
_CREDENTIAL = re.compile(r"(^|_)(auth|credentials?|key|password|secret|token)(_|$)")
_NOT_CREDENTIALS = {"prompt_cache_key"}
_NO_STREAMING = "streaming is not supported"
# How the SDKs send a request, and labels on it. They do not change what is asked. The LiteLLM adapter has its own list.
_NOT_COMPARED = {
    "extra_headers",
    "extra_query",
    "metadata",
    "stream",
    "stream_options",
    "timeout",
    "workspace_id",
}
# Other methods that ask the model. They do not go through ``create``, so a check would miss them.
_OTHER_CALLS = ("parse", "stream", "with_raw_response", "with_streaming_response")


def _is_unset(value: Any) -> bool:
    """None, or what the SDKs put in place of an argument that was not given."""
    return value is None or type(value).__name__ in {"NotGiven", "Omit"}


def _plain_setting(value: Any) -> Any:
    schema = getattr(value, "model_json_schema", None)
    if isinstance(value, type) and callable(schema):  # ``response_format`` can be a Pydantic class.
        return {"name": value.__name__, "schema": schema()}
    return _to_plain(value)


class ModelCall:
    """One model call: its span, and the session that answers it during a check."""

    def __init__(self, span: Any, model: str) -> None:
        self.span = span
        self.model = model
        self.session = active_session()
        self.messages: Any = None

    def refuse(self, reason: str) -> None:
        """This call cannot be recorded. That stops a check or the recording, but never a live call."""
        self.span.set_attribute(NOT_RECORDED, reason)
        if self.session is not None:
            self.session.fail(f"frozen-run miss: model call {self.model}: {reason}")

    def fail(self, message: str) -> NoReturn:
        """Stop the check, because the recording cannot answer this call."""
        self._replay_session().fail(message)

    def _replay_session(self) -> ReplaySession:
        assert self.session is not None  # The adapters read a recorded response only during a check.
        return self.session

    def set(self, key: str, name: str, value: Any, plain: Callable[[Any], Any] = _to_plain) -> Any:
        """Store a value on the span, and return it as plain values."""
        try:
            stored = plain(value)
            self.span.set_attribute(key, attr_value(stored))
            return stored
        except Exception as exc:  # Can come from the value's own code, so its message could hold anything.
            self.refuse(f"{name}: {type(exc).__name__}")
            return None

    def serve(self) -> tuple[list[Any], Any, dict[str, Any]]:
        """The recorded messages, the rest of the response (None in an older recording), and the usage."""
        session = self._replay_session()
        fixture = session.serve(LLM, {"model": self.model, "input_messages": self.messages})
        messages = _validated_output_messages(session, fixture)
        response, usage = fixture.get("response"), fixture.get("usage") or {}
        self.span.set_attribute("gen_ai.output.messages", attr_value(messages))
        if response is not None:
            self.span.set_attribute(RESPONSE, attr_value(response))
        _set_usage_attrs(self.span, usage)
        return messages, response, usage

    def record(self, response: Any, split: Callable[[Any], tuple[Any, list[Any]]], usage: tuple[str, str]) -> Any:
        """Store a live response. ``split`` takes its messages out, and ``usage`` names its two token counts."""

        def rest(value: Any) -> Any:
            others, found = split(value)
            messages.extend(found)
            return others

        messages: list[Any] = []
        if not self.span.is_recording() or NOT_RECORDED in (getattr(self.span, "attributes", None) or {}):
            return response
        self.set(RESPONSE, "response", response, rest)
        self.set("gen_ai.output.messages", "response", messages)
        counts = _get_attr(response, "usage")
        _set_usage_attrs(
            self.span,
            {"input_tokens": _get_attr(counts, usage[0]), "output_tokens": _get_attr(counts, usage[1])},
        )
        return response


@contextmanager
def model_call(
    adapter: str,
    provider: str,
    request: Mapping[str, Any],
    *,
    skipped: Collection[str],
    attributes: Mapping[str, str],
    plain_messages: Callable[[Any], Any] = _to_plain,
) -> Iterator[ModelCall]:
    """Open the span of a model call, and store its request.

    ``attributes`` names the settings that have their own span attribute. Any other goes to ``gen_ai.request.*``.
    """
    model = str(request.get("model") or "")
    tracer = trace.get_tracer(f"freezereplay.{adapter}")
    with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT) as span:
        call = ModelCall(span, model)
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.provider.name", provider)
        span.set_attribute("gen_ai.request.model", model)
        call.messages = call.set("gen_ai.input.messages", "messages", request.get("messages") or [], plain_messages)
        for name, value in request.items():
            if name in {"model", "messages"} or name in skipped or _is_unset(value):
                continue
            if _CREDENTIAL.search(name) and name not in _NOT_CREDENTIALS:
                continue
            call.set(attributes.get(name, f"{REQUEST_PREFIX}{name}"), name, value, _plain_setting)
        if request.get("stream"):
            call.refuse(_NO_STREAMING)
        yield call


# --- Clients of the OpenAI and Anthropic SDKs, which have the same design ---


def dump_response(response: Any) -> dict[str, Any]:
    """Every field that the API sent, also one that the SDK does not know."""
    to_dict = getattr(response, "to_dict", None)
    return to_dict(mode="json", warnings=False) if callable(to_dict) else _to_plain(response)


class _Recorded:
    """A replayed response when no SDK is installed to build one, as with a client of your own."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)
        for name, value in data.items():  # A tool's input stays a dict, as in the SDKs.
            setattr(self, name, value if name == "input" else _recorded(value))

    def model_dump(self, *, exclude_none: bool = False, **_: Any) -> dict[str, Any]:
        return {name: value for name, value in self._data.items() if not (exclude_none and value is None)}


def _recorded(value: Any) -> Any:
    if isinstance(value, dict):
        return _Recorded(value)
    return [_recorded(item) for item in value] if isinstance(value, list) else value


def build_response(resource: Any, default: str, module: str, name: str, data: dict[str, Any]) -> Any:
    """Build a response as the client's SDK does, so an agent can read it like a live one."""
    package, found, _ = type(resource).__module__.partition(".resources.")
    for sdk in (package, default) if found else (default,):  # Other SDKs, such as Groq's, have the same modules.
        try:
            # The name comes from the class of the client, not from a recording or a request.
            # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import
            construct = getattr(importlib.import_module(f"{sdk}.{module}"), name).construct
        except (ImportError, AttributeError):
            continue
        response = construct(**data)
        response._request_id = None  # The SDK reads it from a header, which is not recorded.
        return response
    return _Recorded(data)


class ResourceProxy:
    """The part of a client that has ``create``. A subclass opens the span, and reads and builds responses."""

    def __init__(self, resource: Any, *, provider: str, is_async: bool | None) -> None:
        self._resource = resource
        self._provider = provider
        use_async = _is_async_callable(resource.create) if is_async is None else bool(is_async)
        self.create = self._create_async if use_async else self._create

    def _call(self, request: Mapping[str, Any]) -> Any:
        raise NotImplementedError

    def _record(self, call: ModelCall, response: Any) -> Any:
        raise NotImplementedError

    def _replay(self, call: ModelCall) -> Any:
        raise NotImplementedError

    def _create(self, **kwargs: Any) -> Any:
        request = _without_iterators(kwargs)
        with self._call(request) as call:
            if call.session is not None:
                return self._replay(call)
            return self._record(call, self._resource.create(**request))

    async def _create_async(self, **kwargs: Any) -> Any:
        request = _without_iterators(kwargs)
        with self._call(request) as call:
            if call.session is not None:
                return self._replay(call)
            return self._record(call, await self._resource.create(**request))

    def _refused(self, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        def refused(*args: Any, **kwargs: Any) -> Any:
            with self._call({"model": kwargs.get("model")}) as call:
                call.refuse(f"{name} is not supported. Use create")
                return method(*args, **kwargs)

        return refused

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._resource, name)
        if name not in _OTHER_CALLS:
            return value
        return self._refused(name, value) if callable(value) else _RefusedResource(self, name, value)


class _RefusedResource:
    """``with_raw_response`` or ``with_streaming_response``, which hold their own ``create``."""

    def __init__(self, proxy: ResourceProxy, name: str, resource: Any) -> None:
        self._proxy = proxy
        self._name = name
        self._resource = resource

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._resource, name)
        return self._proxy._refused(self._name, value) if name in {"create", "parse", "stream"} else value


def _without_iterators(request: Mapping[str, Any]) -> dict[str, Any]:
    """The SDKs also take iterators for messages and tools. Those can be read only once."""
    return {name: list(value) if isinstance(value, Iterator) else value for name, value in request.items()}


class ClientProxy:
    """A client that stays wrapped when it is copied with other options."""

    def __init__(self, client: Any, rewrap: Callable[[Any], Any], **parts: Any) -> None:
        self._client = client
        self._rewrap = rewrap
        self.__dict__.update(parts)

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._client, name)
        if name in {"copy", "with_options"} and callable(value):
            return lambda *args, **kwargs: self._rewrap(value(*args, **kwargs))
        return value
