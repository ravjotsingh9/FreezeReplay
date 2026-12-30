# HolmesGPT example

This example records and replays [HolmesGPT](https://github.com/HolmesGPT/holmesgpt), an open-source SRE agent, without changing its source. It shows how to connect an agent that calls models through LiteLLM and has its own tool runner.

The agent investigates a simulated incident: the `checkout-api` pods in `prod` are in `CrashLoopBackOff` because they run out of memory. The tools return fixed data, so you need no Kubernetes cluster. The recording has two Gemini calls and three tool calls. Replaying it needs no API key.

## Setup

HolmesGPT 0.50.0 does not support Python 3.14 or later, and FreezeReplay needs 3.11 or later. Use Python 3.11, 3.12, or 3.13. Run these commands from the root of the repository:

```bash
python3.12 -m venv ../.venv-holmesgpt
source ../.venv-holmesgpt/bin/activate
pip install --upgrade pip
pip install -e . -r examples/holmesgpt/requirements.txt
```

## Replay the recording

```bash
freezereplay check --agent-config examples/holmesgpt/freezereplay.agent.yaml
```

The output is `PASS (5 calls, 0 drifts)`.

CI runs this replay for every pull request.

## Record, freeze, and check

```bash
export GEMINI_API_KEY="your-gemini-api-key"

# 1. Run HolmesGPT with Gemini. Writes examples/holmesgpt/runs/live.json, which Git ignores.
python examples/holmesgpt/holmes_agent.py

# 2. Freeze the run. Review the file before you commit it.
freezereplay freeze --run examples/holmesgpt/runs/live.json --out examples/holmesgpt/frozen/k8s-checkout-oom.json

# 3. Replay it without an API key.
unset GEMINI_API_KEY
freezereplay check --agent-config examples/holmesgpt/freezereplay.agent.yaml
```

From inside `examples/holmesgpt`, `python holmes_agent.py`, `freezereplay freeze`, and `freezereplay check` work without path options.

## See a check fail

Change `SYSTEM_PROMPT` in `holmes_agent.py` and run the check again. It stops at the first model call and shows the changed text.

Then undo that and change a tool's name or description in `sre_tools.py`. Tool definitions are compared after the replay, so this time the agent runs to the end before the check fails with the changed field.

## How the adapter works

- `adapter.py` has two subclasses of HolmesGPT classes:
  - `FreezeReplayLLM` passes the `litellm` module through `freezereplay.litellm.wrap`, which records each model call and answers it during a check. HolmesGPT lets a tracer replace the module, so the adapter gives it a tracer that does only this.
  - `FreezeReplayToolCallingLLM` records an `execute_tool <name>` span for each tool call. During a check, it returns the recorded `StructuredToolResult`.
- `sre_tools.py` has the simulated tools: `get_pod_status`, `get_pod_logs`, and `get_recent_deployments`.
- `holmes_agent.py` is the entry point for the live run and for `freezereplay check`.

HolmesGPT normally runs the tool calls of one model response in parallel. The adapter replaces its thread pool with a single worker, so tool calls run one at a time, in the order the model asked for them. This keeps the order of tool messages the same in every run.

The adapter overrides private parts of HolmesGPT, so `requirements.txt` pins the exact version. It also uses `use_session` from `freezereplay.replay`, which is not part of the [public API](../../docs/guide.md#public-api) and can change without notice.

## Environment variables

All are optional, except that a live run needs an API key.

| Variable | Default | Use |
| --- | --- | --- |
| `HOLMES_MODEL` | `gemini/gemini-3.5-flash-lite` | The LiteLLM model name. A check fails if it differs from the recording |
| `HOLMES_PROVIDER` | `google` | The value of `gen_ai.provider.name`. It also selects the API key, so set it to match the model: `google`, `openai`, or `anthropic` |
| `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` | not set | The key for the provider. Needed only for a live run |
| `HOLMES_MAX_RPM` | `10` | The most live model requests per minute. `0` removes the limit |
