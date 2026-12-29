"""A small incident agent with steps, an early lookup, two parallel lookups, and two models."""

from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor

from opentelemetry import trace

from freezereplay.adapters._common import _validated_output_messages
from freezereplay.path import LLM
from freezereplay.record import attr_value
from freezereplay.replay import active_session

SYSTEM = "You investigate incidents. Name the cause."
PROVIDER = "example-provider"


def run_agent(task):
    tracer = trace.get_tracer("pool")
    session = active_session()
    if session is None:
        raise RuntimeError("pool agent requires an active ReplaySession")

    def tool(request):
        active = active_session()
        if active is None:
            raise RuntimeError("pool agent requires an active ReplaySession")
        with tracer.start_as_current_span(f"execute_tool {request['name']}") as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", request["name"])
            span.set_attribute("gen_ai.tool.call.id", request["id"])
            span.set_attribute("gen_ai.tool.call.arguments", attr_value(request["arguments"]))
            result = active.serve_tool(request["name"], request["arguments"])
            span.set_attribute("gen_ai.tool.call.result", attr_value(result))
            return result

    def chat(messages):
        fixture = session.serve(LLM, {"input_messages": messages})
        output = _validated_output_messages(session, fixture)
        model = fixture.get("model") or "frozen"
        usage = fixture.get("usage") or {}
        with tracer.start_as_current_span(f"chat {model}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.provider.name", PROVIDER)
            span.set_attribute("gen_ai.request.model", model)
            span.set_attribute("gen_ai.input.messages", attr_value(messages))
            span.set_attribute("gen_ai.output.messages", attr_value(output))
            span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
            span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
        messages.append(output[0])
        return output[0]

    with tracer.start_as_current_span("invoke_agent pool") as root:
        root.set_attribute("gen_ai.operation.name", "invoke_agent")
        root.set_attribute("gen_ai.agent.name", "pool")
        root.set_attribute("gen_ai.provider.name", PROVIDER)
        root.set_attribute("freezereplay.task.id", task["id"])
        root.set_attribute("freezereplay.task.prompt", task["prompt"])
        with tracer.start_as_current_span("phase evidence"):
            alert = tool({"id": "early_1", "name": "get_alert", "arguments": {"service": "checkout"}})
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{task['prompt']} {alert}"}]
        with tracer.start_as_current_span("phase investigate"):
            requests = chat(messages)["tool_calls"]
            with ThreadPoolExecutor(len(requests)) as pool:
                jobs = [pool.submit(contextvars.copy_context().run, tool, request) for request in requests]
            for request, job in zip(requests, jobs, strict=True):
                messages.append({"role": "tool", "tool_call_id": request["id"], "content": job.result()})
            answer = chat(messages)["content"]
        root.set_attribute("freezereplay.final_answer", answer)
    return answer
