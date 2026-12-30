"""FreezeReplay adapter for OpenAI and OpenAI-compatible clients.

FreezeReplay does not import ``openai`` until a check replays a response.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from freezereplay.adapters._common import _get_attr
from freezereplay.adapters._model_call import (
    _NOT_COMPARED,
    ClientProxy,
    ModelCall,
    ResourceProxy,
    _is_unset,
    build_response,
    dump_response,
    model_call,
)


def _split(response: Any) -> tuple[Any, list[Any]]:
    dumped = dump_response(response)
    choices = [dict(choice) for choice in dumped["choices"]]
    messages = [choice.pop("message") for choice in choices]
    return {**dumped, "choices": choices}, messages


def _older_response(model: str, messages: list[Any], usage: Mapping[str, Any]) -> dict[str, Any]:
    """The rest of a response that was recorded without it: an older recording, or an agent's own spans."""
    counts = (usage.get("input_tokens"), usage.get("output_tokens"))
    return {
        "id": "chatcmpl-freezereplay",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {"index": index, "finish_reason": "tool_calls" if _get_attr(message, "tool_calls") else "stop"}
            for index, message in enumerate(messages)
        ],
        "usage": None
        if counts == (None, None)
        else {
            "prompt_tokens": counts[0],
            "completion_tokens": counts[1],
            "total_tokens": None if None in counts else sum(counts),
        },
    }


class _Completions(ResourceProxy):
    def _call(self, request: Mapping[str, Any]) -> Any:
        attributes = {"tools": "gen_ai.tool.definitions"}
        if _is_unset(request.get("max_tokens")) and isinstance(request.get("max_completion_tokens"), int):
            # OpenTelemetry has one name for both. The own name is stored too, because models can refuse one of them.
            request = {**request, "max_tokens": request["max_completion_tokens"]}
        return model_call("openai", self._provider, request, skipped=_NOT_COMPARED, attributes=attributes)

    def _record(self, call: ModelCall, response: Any) -> Any:
        return call.record(response, _split, ("prompt_tokens", "completion_tokens"))

    def _replay(self, call: ModelCall) -> Any:
        messages, response, usage = call.serve()
        if response is None:
            response = _older_response(call.model, messages, usage)
        if not isinstance(response, dict) or len(response.get("choices") or []) != len(messages):
            call.session.fail("frozen-run miss: the recorded model call has no OpenAI response. Record it again")
        choices = [
            {**choice, "message": message} for choice, message in zip(response["choices"], messages, strict=True)
        ]
        data = {**response, "choices": choices}
        return build_response(self._resource, "openai", "types.chat", "ChatCompletion", data)


def wrap(client: Any, *, provider: str = "openai", is_async: bool | None = None) -> Any:
    """Wrap a sync or async OpenAI-compatible client to record and replay ``chat.completions.create`` calls."""

    def rewrap(other: Any) -> Any:
        return wrap(other, provider=provider, is_async=is_async)

    completions = _Completions(client.chat.completions, provider=provider, is_async=is_async)
    return ClientProxy(client, rewrap, chat=ClientProxy(client.chat, rewrap, completions=completions))
