"""FreezeReplay adapter for LiteLLM, which gives many providers, such as Gemini, one interface.

FreezeReplay does not import ``litellm`` until an agent uses this adapter.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from typing import Any

from freezereplay.adapters._common import _to_plain
from freezereplay.adapters._model_call import ModelCall, model_call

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


def _copied(value: Any) -> Any:
    """Copy lists and dicts, but not the objects in them, such as a Pydantic class or a client."""
    if type(value) is dict:
        return {key: _copied(item) for key, item in value.items()}
    if type(value) is list:
        return [_copied(item) for item in value]
    return value


def _split(response: Any) -> tuple[Any, list[Any]]:
    dumped = _dump(response, mode="json")
    return dumped, [choice.pop("message") for choice in dumped["choices"]]


def _record(call: ModelCall, response: Any) -> Any:
    return call.record(response, _split, ("prompt_tokens", "completion_tokens"))


def _replay(call: ModelCall) -> Any:
    messages, response, _ = call.serve()
    if not isinstance(response, dict) or len(response.get("choices") or []) != len(messages):
        call.session.fail("frozen-run miss: the recorded model call has no LiteLLM response. Record it again")
    choices = [{**choice, "message": message} for choice, message in zip(response["choices"], messages, strict=True)]
    return importlib.import_module("litellm").ModelResponse(**{**response, "choices": choices})


class _LiteLLMProxy:
    def __init__(self, client: Any, *, provider: str | None) -> None:
        self._client = client
        self._provider = provider
        self._skipped = _NOT_COMPARED | _own_arguments()
        self._positional = list(inspect.signature(client.completion).parameters)

    def completion(self, *args: Any, **kwargs: Any) -> Any:
        with self._call(args, kwargs) as call:
            if call.session is not None:
                return _replay(call)
            return _record(call, self._client.completion(*self._sent(args), **self._sent(kwargs)))

    async def acompletion(self, *args: Any, **kwargs: Any) -> Any:
        with self._call(args, kwargs) as call:
            if call.session is not None:
                return _replay(call)
            return _record(call, await self._client.acompletion(*self._sent(args), **self._sent(kwargs)))

    def _sent(self, arguments: Any) -> Any:
        """Copy what is compared, because some versions of LiteLLM edit the tools they are given.

        A check makes no live call, so there the agent would send the unedited tools, and fail.
        """
        if isinstance(arguments, tuple):
            return tuple(_copied(value) for value in arguments)
        return {name: value if name in self._skipped else _copied(value) for name, value in arguments.items()}

    def _call(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        request = {**dict(zip(self._positional, args, strict=False)), **kwargs}
        model = str(request.get("model") or "")
        return model_call(
            "litellm",
            self._provider or (model.split("/")[0] if "/" in model else "litellm"),
            request,
            skipped=self._skipped,
            attributes={"tools": "gen_ai.tool.definitions"},
            plain_messages=_plain_messages,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def wrap(client: Any, *, provider: str | None = None) -> Any:
    """Wrap the ``litellm`` module to record and replay ``completion`` and ``acompletion``.

    ``provider`` is the recorded provider name. It defaults to the first part of the model name, such as
    ``gemini`` for ``gemini/gemini-3.5-flash-lite``.
    """
    return _LiteLLMProxy(client, provider=provider)
