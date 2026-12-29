"""Offline OpenAI-compatible stand-in and order data for the refund demo. No API keys."""

from __future__ import annotations

import json
from typing import Any

ORDERS = {
    "1842": {
        "order_id": "1842",
        "item": "canvas tote",
        "status": "delivered",
        "issue": "arrived damaged",
        "refund_eligible": True,
    }
}


class _Function:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "arguments": self.arguments}
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _ToolCall:
    def __init__(self, id: str, function: _Function, type: str = "function") -> None:
        self.id = id
        self.type = type
        self.function = function

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(exclude_none=exclude_none),
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _Message:
    def __init__(
        self,
        role: str,
        content: Any = None,
        tool_calls: list[_ToolCall] | None = None,
    ) -> None:
        self.role = role
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls is not None or not exclude_none:
            data["tool_calls"] = (
                [tc.model_dump(exclude_none=exclude_none) for tc in self.tool_calls]
                if self.tool_calls is not None
                else None
            )
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _Choice:
    def __init__(self, index: int, message: _Message, finish_reason: str) -> None:
        self.index = index
        self.message = message
        self.finish_reason = finish_reason

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "index": self.index,
            "message": self.message.model_dump(exclude_none=exclude_none),
            "finish_reason": self.finish_reason,
        }
        return {k: v for k, v in data.items() if v is not None} if exclude_none else data


class _Usage:
    def __init__(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


class _Completion:
    def __init__(self, id: str, model: str, choices: list[_Choice], usage: _Usage) -> None:
        self.id = id
        self.object = "chat.completion"
        self.model = model
        self.choices = choices
        self.usage = usage

    def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": self.object,
            "model": self.model,
            "choices": [choice.model_dump(exclude_none=exclude_none) for choice in self.choices],
            "usage": self.usage.model_dump(exclude_none=exclude_none),
        }


def _plain_message(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    model_dump = getattr(message, "model_dump", None)
    if callable(model_dump):
        return model_dump(exclude_none=True)
    return {"role": getattr(message, "role", None), "content": getattr(message, "content", None)}


def _count_tokens(payload: Any) -> int:
    return max(1, len(str(payload).split()))


class _Completions:
    def create(self, *, model: str = "mock-refund", messages: list[Any], **_: Any) -> _Completion:
        plain = [_plain_message(m) for m in messages]
        tool_results = [m for m in plain if m.get("role") == "tool"]
        prompt_tokens = _count_tokens(plain)

        if not tool_results:
            message = _Message(
                role="assistant",
                content=None,
                tool_calls=[
                    _ToolCall(
                        id="call_lookup_1842",
                        type="function",
                        function=_Function(
                            name="lookup_order",
                            arguments=json.dumps({"order_id": "1842"}),
                        ),
                    )
                ],
            )
            finish_reason = "tool_calls"
        else:
            raw_content = tool_results[-1].get("content")
            order = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
            if isinstance(order, dict) and order.get("found") and order.get("refund_eligible"):
                text = f"Refunded order {order['order_id']}: {order['item']} ({order['issue']})."
            else:
                text = "I could not confirm a refund for that order."
            message = _Message(role="assistant", content=text)
            finish_reason = "stop"

        completion_tokens = _count_tokens([message.model_dump(exclude_none=True)])
        return _Completion(
            id="chatcmpl-mock-refund",
            model=model,
            choices=[_Choice(index=0, message=message, finish_reason=finish_reason)],
            usage=_Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        )


class _Chat:
    def __init__(self) -> None:
        self.completions = _Completions()


class MockOpenAI:
    """Deterministic two-step refund policy: look up the order, then answer."""

    model_name = "mock-refund"

    def __init__(self) -> None:
        self.chat = _Chat()
