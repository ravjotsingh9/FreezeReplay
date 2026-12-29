"""Minimal refund fixture agent that records one offline run as a GenAI span tree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mocks import ORDERS, MockOpenAI

import freezereplay

TASK = {
    "id": "refund-1842",
    "prompt": "Please refund order 1842. The customer says the item arrived damaged.",
}

MODEL = "mock-refund"

SYSTEM_PROMPT = (
    "You are a refund agent. Look up the order with lookup_order, then tell the customer whether the refund was issued."
)

client = freezereplay.openai.wrap(MockOpenAI(), provider="freezereplay.mock")


@freezereplay.tool
def lookup_order(order_id: str) -> dict[str, Any]:
    order = ORDERS.get(str(order_id))
    if order is None:
        return {"order_id": str(order_id), "found": False}
    return {"found": True, **order}


TOOLS = {"lookup_order": lookup_order}


@freezereplay.agent("refund")
def run_agent(task: dict[str, Any] = TASK) -> str:
    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]

    for _ in range(4):
        response = client.chat.completions.create(model=MODEL, messages=messages)
        assistant = response.choices[0].message

        tool_calls = assistant.tool_calls or []
        if not tool_calls:
            return assistant.content or ""
        calls = [call.model_dump(exclude_none=True) for call in tool_calls]
        messages.append({"role": "assistant", "content": assistant.content, "tool_calls": calls})

        for call in tool_calls:
            tool = TOOLS.get(call.function.name)
            if tool is None:
                raise KeyError(f"unknown tool {call.function.name}")
            result = tool(**json.loads(call.function.arguments))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.function.name,
                    "content": json.dumps(result),
                }
            )
    raise RuntimeError("agent loop exceeded max steps")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the FreezeReplay recording demo.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs") / "live.json",
        help="Where to write the versioned run JSON.",
    )
    args = parser.parse_args(argv)

    with freezereplay.record_run() as exporter:
        final_answer = run_agent(TASK)
    out_path = freezereplay.write_run(exporter.spans, TASK, final_answer, args.out)
    tree = json.loads(out_path.read_text(encoding="utf-8"))

    print(f"task: {TASK['id']}")
    print(f"answer: {final_answer}")
    print(f"wrote: {out_path}")
    print(
        "tokens: "
        f"{tree['token_totals']['total_tokens']} "
        f"(in {tree['token_totals']['input_tokens']}, "
        f"out {tree['token_totals']['output_tokens']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
