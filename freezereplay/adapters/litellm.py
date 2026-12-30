"""FreezeReplay adapter for LiteLLM, which gives many providers, such as Gemini, one interface.

FreezeReplay does not import ``litellm`` until an agent uses this adapter.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import SpanKind

from freezereplay.adapters._common import _get_attr, _set_usage_attrs, _to_plain, _validated_output_messages
from freezereplay.path import LLM, REQUEST_PREFIX, RESPONSE
from freezereplay.record import NOT_RECORDED, attr_value
from freezereplay.replay import active_session

# How a request is sent, not what is asked. LiteLLM's own lists of such arguments are added to these.
_NOT_COMPARED = {
    "api_base",
    "api_key",
    "api_version",
    "base_url",
    "deployment_id",
    "extra_headers",
    "headers",
    "metadata",
    "model_list",
    "organization",
    "shared_session",
    "stream",
    "stream_options",
    "timeout",
}
# In LiteLLM's list of its own arguments, but they change what the model is asked or how its answer is read.
_COMPARED = {
    "custom_llm_provider",
    "enable_json_schema_validation",
    "litellm_system_prompt",
    "prompt_id",
    "prompt_label",
    "prompt_variables",
    "prompt_version",
}
# An argument that no list has could still hold a credential. ``max_tokens`` and ``prompt_cache_key`` do not.
_CREDENTIAL = re.compile(r"(^|_)(auth|credentials?|key|password|secret|token)(_|$)")
_NOT_CREDENTIALS = {"prompt_cache_key"}
_NO_STREAMING = "streaming is not supported"


def _own_arguments() -> set[str]:
    """The arguments that LiteLLM keeps for itself, such as credentials, prices, and logging."""
    names: set[str] = set()
    try:
        names.update(importlib.import_module("litellm.types.utils").all_litellm_params)
        names.update(importlib.import_module("litellm.types.router").CredentialLiteLLMParams.model_fields)
    except (ImportError, AttributeError):  # Another version of LiteLLM. The names above still apply.
        pass
    return names - _COMPARED


def _dump(value: Any, **options: Any) -> Any:
    """A model as plain values. LiteLLM puts dicts where its types say objects, which Pydantic warns about."""
    if callable(getattr(value, "model_dump", None)) and not isinstance(value, type):
        return value.model_dump(warnings=False, **options)
    return _to_plain(value)


def _plain_messages(messages: Any) -> Any:
    if not isinstance(messages, (list, tuple)):
        return _to_plain(messages)
    return [_to_plain(_dump(message, exclude_none=True)) for message in messages]


def _plain_setting(value: Any) -> Any:
    schema = getattr(value, "model_json_schema", None)
    if isinstance(value, type) and callable(schema):  # ``response_format`` can be a Pydantic class.
        return {"name": value.__name__, "schema": schema()}
    return _to_plain(value)


def _copied(value: Any) -> Any:
    """Copy lists and dicts, but not the objects in them, such as a Pydantic class or a client."""
    if type(value) is dict:
        return {key: _copied(item) for key, item in value.items()}
    if type(value) is list:
        return [_copied(item) for item in value]
    return value


class _Call:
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

    def set(self, key: str, name: str, value: Any, plain: Any = _to_plain) -> Any:
        """Store a value on the span, and return it as plain values."""
        try:
            stored = plain(value)
            self.span.set_attribute(key, attr_value(stored))
            return stored
        except Exception as exc:  # Can come from the value's own code, so its message could hold anything.
            self.refuse(f"{name}: {type(exc).__name__}")
            return None

    def replay(self) -> Any:
        fixture = self.session.serve(LLM, {"model": self.model, "input_messages": self.messages})
        messages = _validated_output_messages(self.session, fixture)
        response = fixture.get("response")
        if not isinstance(response, dict) or len(response.get("choices") or []) != len(messages):
            self.session.fail("frozen-run miss: the recorded model call has no LiteLLM response. Record it again")
        self.span.set_attribute("gen_ai.output.messages", attr_value(messages))
        self.span.set_attribute(RESPONSE, attr_value(response))
        _set_usage_attrs(self.span, fixture.get("usage") or {})
        choices = [
            {**choice, "message": message} for choice, message in zip(response["choices"], messages, strict=True)
        ]
        return importlib.import_module("litellm").ModelResponse(**{**response, "choices": choices})

    def record(self, response: Any) -> Any:
        def split(value: Any) -> dict[str, Any]:
            dumped = _dump(value, mode="json")
            messages.extend(choice.pop("message") for choice in dumped["choices"])
            return dumped

        messages: list[Any] = []
        if not self.span.is_recording() or NOT_RECORDED in (getattr(self.span, "attributes", None) or {}):
            return response
        self.set(RESPONSE, "response", response, split)
        self.set("gen_ai.output.messages", "response", messages)
        usage = _get_attr(response, "usage")
        _set_usage_attrs(
            self.span,
            {
                "input_tokens": _get_attr(usage, "prompt_tokens"),
                "output_tokens": _get_attr(usage, "completion_tokens"),
            },
        )
        return response


class _LiteLLMProxy:
    def __init__(self, client: Any, *, provider: str | None) -> None:
        self._client = client
        self._provider = provider
        self._skipped = _NOT_COMPARED | _own_arguments()
        self._positional = list(inspect.signature(client.completion).parameters)

    def completion(self, *args: Any, **kwargs: Any) -> Any:
        with self._call(args, kwargs) as call:
            if call.session is not None:
                return call.replay()
            return call.record(self._client.completion(*self._sent(args), **self._sent(kwargs)))

    async def acompletion(self, *args: Any, **kwargs: Any) -> Any:
        with self._call(args, kwargs) as call:
            if call.session is not None:
                return call.replay()
            return call.record(await self._client.acompletion(*self._sent(args), **self._sent(kwargs)))

    def _sent(self, arguments: Any) -> Any:
        """Copy what is compared, because some versions of LiteLLM edit the tools they are given.

        A check makes no live call, so there the agent would send the unedited tools, and fail.
        """
        if isinstance(arguments, tuple):
            return tuple(_copied(value) for value in arguments)
        return {name: value if name in self._skipped else _copied(value) for name, value in arguments.items()}

    @contextmanager
    def _call(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Iterator[_Call]:
        request = {**dict(zip(self._positional, args, strict=False)), **kwargs}
        model = str(request.pop("model", "") or "")
        tracer = trace.get_tracer("freezereplay.litellm")
        with tracer.start_as_current_span(f"chat {model}", kind=SpanKind.CLIENT) as span:
            call = _Call(span, model)
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute(
                "gen_ai.provider.name", self._provider or (model.split("/")[0] if "/" in model else "litellm")
            )
            span.set_attribute("gen_ai.request.model", model)
            messages = request.pop("messages", None) or []
            call.messages = call.set("gen_ai.input.messages", "messages", messages, _plain_messages)
            for name, value in request.items():
                if value is None or name in self._skipped:
                    continue
                if _CREDENTIAL.search(name) and name not in _NOT_CREDENTIALS:
                    continue
                key = "gen_ai.tool.definitions" if name == "tools" else f"{REQUEST_PREFIX}{name}"
                call.set(key, name, value, _plain_setting)
            if request.get("stream"):
                call.refuse(_NO_STREAMING)
            yield call

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def wrap(client: Any, *, provider: str | None = None) -> Any:
    """Wrap the ``litellm`` module to record and replay ``completion`` and ``acompletion``.

    ``provider`` is the recorded provider name. It defaults to the first part of the model name, such as
    ``gemini`` for ``gemini/gemini-3.5-flash-lite``.
    """
    return _LiteLLMProxy(client, provider=provider)
