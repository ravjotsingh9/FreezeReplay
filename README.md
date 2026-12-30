# FreezeReplay

**Freeze the model. Replay the system. Fail on drift.**

FreezeReplay is a regression gate for AI agents in CI. It records a live agent run and freezes the model responses and tool results into a deterministic fixture. On each pull request, it replays your agent code against that frozen recording and fails the check with a field-level diff if the agent's execution diverges.

An execution path covers the model and tool calls, their order (allowing unordered execution within parallel groups), their prompts, parameters, arguments, and results, and the final answer.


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

## Use it with your agent

FreezeReplay is not on PyPI yet, and no release is tagged. Install it from Git. To pin a version, add `@` and a commit SHA to the URL:

```bash
pip install "git+https://github.com/ravjotsingh9/FreezeReplay.git"
```

Wrap your LLM client (`freezereplay.openai.wrap`, `freezereplay.anthropic.wrap`, or `freezereplay.litellm.wrap` for Gemini and others), decorate your tools with `@freezereplay.tool`, and check against a frozen recording:

```python
import freezereplay
from openai import OpenAI

client = freezereplay.openai.wrap(OpenAI())


@freezereplay.tool
def get_weather(city: str) -> dict:
    return {"city": city, "sky": "sunny"}


def run_agent(task):
    resp = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": task["prompt"]}])
    return resp.choices[0].message.content


verdict = freezereplay.check("frozen/weather-paris.json", agent=run_agent)
assert verdict["verdict"] == "pass"
```

1. **Record** one live run with `freezereplay.record_run()` and `freezereplay.write_run(...)`.
2. **Freeze** it with `freezereplay freeze`. Review the file, then commit it.
3. **Check** each pull request with `freezereplay check`.

To record and freeze in one step, call `freezereplay.check(..., update=True)`.


The [guide](docs/guide.md) has full OpenAI and custom OpenTelemetry examples, and notes on Anthropic, Gemini through LiteLLM, and async agents.

## Limits

- It does not judge whether an answer is good or correct.
- It does not predict how a live model will respond to a changed prompt.
- It does not run or test your tools during a check. Tool results come from the recording. A call that a background thread makes after the check has ended runs live.
- It does not block network access. It replays only `chat.completions.create` on a client from `freezereplay.openai.wrap`, `messages.create` on a client from `freezereplay.anthropic.wrap`, `completion` and `acompletion` on `freezereplay.litellm.wrap(litellm)`, `@freezereplay.tool` functions, and calls served through `active_session()`. Other methods of a wrapped client, such as `responses.create`, go to the live API.
- It does not support streaming responses (`stream=True`) in the wrapped clients.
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
