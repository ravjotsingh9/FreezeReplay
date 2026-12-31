# FreezeReplay

**Freeze the model. Replay the system. Fail on drift.**

FreezeReplay is a regression gate for AI agents in CI. It records a live agent run and freezes the model responses and tool results into a deterministic fixture. On each pull request, it replays your agent code against that frozen recording and fails the check with a field-level diff if the agent's execution diverges.

An execution path covers the model and tool calls, their order (allowing unordered execution within parallel groups), their prompts, parameters, arguments, and results, and the final answer.

It works best with **Gemini, through [LiteLLM](https://github.com/BerriAI/litellm)**:

- **What you ask is compared.** A check fails when a prompt, a tool, or a model setting changes, including Gemini's own, such as `safety_settings`. The [guide](docs/guide.md#1-connect-your-agent) lists the few settings that are left out, such as timeouts.
- **Responses are replayed in full.** A replayed response has the recorded finish reason, token details, and thought signatures. A check fails if your agent loses a signature that Gemini needs for its next tool call.
- **Checks need no API key**, so they also run on pull requests from forks.

The same wrapper accepts the other LiteLLM providers, but only Gemini is tested. There are also wrappers for the [OpenAI and Anthropic clients](#openai-anthropic-and-other-clients).

## Try it

The demo agent runs offline. It needs Python 3.11 or later and no API key.

```bash
git clone https://github.com/ravjotsingh9/FreezeReplay.git
cd FreezeReplay
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
pip install -e .
freezereplay check --agent-config examples/refund/freezereplay.agent.yaml
```

The output is `PASS (3 calls, 0 drifts)`.

Now break it. In `examples/refund/refund_agent.py`, change `You are a refund agent.` to `You are a support agent.` and run the check again. After the JSON verdict, it prints:

```text
FAIL: frozen-run miss: model call mock-refund does not match the recording
  step: 1 of 3, model call mock-refund
  changed: input_messages[0].content (system message)
    - You are a refund agent. Look up the order with lookup_order, then tell the customer whether the refund was issued.
    + You are a support agent. Look up the order with lookup_order, then tell the customer whether the refund was issued.
  next: If this change is intended, record the agent again. If not, undo it.
```

To replay a recording that was made with live Gemini and a real Kubernetes cluster, see the [HolmesGPT example](examples/holmesgpt/README.md). It checks an open-source SRE agent, and CI runs it for every pull request.

## Use it with Gemini

FreezeReplay is not on PyPI yet, and no release is tagged. Install it from Git. To pin a version, add `@` and a commit SHA to the URL:

```bash
pip install litellm "git+https://github.com/ravjotsingh9/FreezeReplay.git"
```

Wrap LiteLLM with `freezereplay.litellm.wrap` and decorate your tools with `@freezereplay.tool`. Save this as `agent.py`:

```python
import json

import litellm

import freezereplay

TASK = {"id": "weather-paris", "prompt": "What is the weather in Paris?"}
MODEL = "gemini/gemini-3.5-flash-lite"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]
llm = freezereplay.litellm.wrap(litellm)


@freezereplay.tool
def get_weather(city: str) -> dict:
    return {"city": city, "sky": "sunny"}


def run_agent(task):
    messages = [{"role": "user", "content": task["prompt"]}]
    while True:
        message = llm.completion(model=MODEL, messages=messages, tools=TOOLS).choices[0].message
        if not message.tool_calls:
            return message.content
        messages.append(message)  # Send it back unchanged. It holds Gemini's thought signature.
        for call in message.tool_calls:
            result = get_weather(**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})


if __name__ == "__main__":
    with freezereplay.record_run() as exporter:
        answer = run_agent(TASK)
    freezereplay.write_run(exporter.spans, TASK, answer, "runs/live.json")
```

Save this next to it as `freezereplay.agent.yaml`:

```yaml
schema_version: freezereplay.agent.v1
task_id: weather-paris
entry_point: agent.py
callable: run_agent
frozen: frozen/weather-paris.json
```

Record one live run and freeze it. Only this step needs a key:

```bash
export GEMINI_API_KEY="your-gemini-api-key"
python agent.py
freezereplay freeze
```

Review `frozen/weather-paris.json`, then commit it. Keep `runs/` out of Git. Now check your agent, also in [CI](docs/guide.md#4-run-it-in-ci):

```bash
freezereplay check
```

If you change the agent on purpose, record it again with `freezereplay check --update`.

## OpenAI, Anthropic, and other clients

| Your agent calls | Use |
| --- | --- |
| Gemini, or another provider, through LiteLLM | `freezereplay.litellm.wrap(litellm)` |
| The OpenAI client, or one that is compatible with it | `freezereplay.openai.wrap(OpenAI())` |
| The Anthropic client | `freezereplay.anthropic.wrap(Anthropic())` |
| Something else, such as Google's own `google-genai` SDK | Your own spans, with [custom instrumentation](docs/guide.md#advanced--custom-instrumentation) |

The [guide](docs/guide.md) has a full OpenAI example, and notes on Anthropic, async agents, and pytest.

## Limits

- It does not judge whether an answer is good or correct.
- It does not predict how a live model will respond to a changed prompt.
- It does not run or test your tools during a check. Tool results come from the recording. A call that a background thread makes after the check has ended runs live.
- It does not block network access. It replays only `chat.completions.create` on a client from `freezereplay.openai.wrap`, `messages.create` on a client from `freezereplay.anthropic.wrap`, `completion` and `acompletion` on `freezereplay.litellm.wrap(litellm)`, `@freezereplay.tool` functions, and calls served through `active_session()`. Other methods of a wrapped client, such as `responses.create`, go to the live API.
- It does not support streaming responses (`stream=True`) in the wrapped clients. A recording or check that meets one stops.
- The OpenAI and Anthropic wrappers are tested with the real SDKs against a local server, but not yet with the live APIs. Only Gemini is.
- A model call that failed, such as after a rate limit, is not replayed, so a check does not test how your agent handles it ([#5](https://github.com/ravjotsingh9/FreezeReplay/issues/5)).
- A passing check shows only that the agent repeats one recorded run. It says nothing about other inputs.
- Redaction cannot find every secret or all personal data. Review each frozen recording before you commit it.

## Documentation

- [Guide](docs/guide.md): connect an agent, run it in CI, and set the policy
- [Recordings](docs/recordings.md): redaction, review, and what is verified
- [Architecture](docs/architecture.md): how the code is organized
- [Glossary](docs/glossary.md): core terms (span, frozen run, fixture, drift, policy, verdict)
- [HolmesGPT example](examples/holmesgpt/README.md): replay a recorded run of the open-source HolmesGPT SRE agent without an API key
- [Contributing](CONTRIBUTING.md): development setup and tests

## License

[MIT](LICENSE)
