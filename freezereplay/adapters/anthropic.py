"""FreezeReplay adapter for Anthropic clients.

FreezeReplay does not import ``anthropic`` until a check replays a response.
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
    build_response,
    dump_response,
    model_call,
)

_ATTRIBUTES = {"system": "gen_ai.system_instructions", "tools": "gen_ai.tool.definitions"}


def _split(response: Any) -> tuple[Any, list[Any]]:
    dumped = dict(dump_response(response))
    return dumped, [{"role": dumped.pop("role"), "content": dumped.pop("content")}]


def _older_response(model: str, content: list[Any], usage: Mapping[str, Any]) -> dict[str, Any]:
    """The rest of a response that was recorded without it: an older recording, or an agent's own spans."""
    has_tool_use = any(_get_attr(block, "type") == "tool_use" for block in content)
    return {
        "id": "msg_freezereplay",
        "type": "message",
        "model": model,
        "stop_reason": "tool_use" if has_tool_use else "end_turn",
        "stop_sequence": None,
        "usage": dict(usage) or None,
    }


class _Messages(ResourceProxy):
    def _call(self, request: Mapping[str, Any]) -> Any:
        return model_call("anthropic", self._provider, request, skipped=_NOT_COMPARED, attributes=_ATTRIBUTES)

    def _record(self, call: ModelCall, response: Any) -> Any:
        return call.record(response, _split, ("input_tokens", "output_tokens"))

    def _replay(self, call: ModelCall) -> Any:
        messages, response, usage = call.serve()
        content = _get_attr(messages[0], "content") or []
        if isinstance(content, str):  # From an agent's own spans.
            content = [{"type": "text", "text": content}]
        if response is None:
            response = _older_response(call.model, content, usage)
        if not isinstance(response, dict) or "stop_reason" not in response:
            call.session.fail("frozen-run miss: the recorded model call has no Anthropic response. Record it again")
        data = {**response, "role": _get_attr(messages[0], "role") or "assistant", "content": content}
        return build_response(self._resource, "anthropic", "types", "Message", data)


def wrap(client: Any, *, provider: str = "anthropic", is_async: bool | None = None) -> Any:
    """Wrap a sync or async Anthropic client to record and replay ``messages.create`` calls."""

    def rewrap(other: Any) -> Any:
        return wrap(other, provider=provider, is_async=is_async)

    messages = _Messages(client.messages, provider=provider, is_async=is_async)
    return ClientProxy(client, rewrap, messages=messages)
