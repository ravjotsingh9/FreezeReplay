# HolmesGPT example

This example records and replays [HolmesGPT](https://github.com/HolmesGPT/holmesgpt), an open-source SRE agent, without changing its source. It shows how to connect an agent that calls models through LiteLLM and has its own tool runner.

HolmesGPT investigates a real incident in a small Kubernetes cluster: a new version of `checkout-api` in `prod` is in `CrashLoopBackOff`, because it loads too much into memory. The agent uses HolmesGPT's own `kubernetes/core` and `kubernetes/logs` tools, which only read. The prompt names neither the tools nor the cause.

Replaying the recording needs no API key, no cluster, and no `kubectl`.

> **The current recording:** the tool results come from a real cluster. The model's answers come from a local stand-in for Gemini, and will be replaced by the first recording made with the [manual job](#record-on-github).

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

The output starts with `PASS`. CI runs this replay for every pull request.

## Record on GitHub

The workflow [`record-holmesgpt.yml`](../../.github/workflows/record-holmesgpt.yml) records the example with live Gemini. Only the owner of the repository can run it.

One-time setup, in the settings of the repository:

1. Under **Environments**, create `holmesgpt-recording`.
2. Turn on **Required reviewers**, and add only the owner. Leave **Prevent self-review** off.
3. Under **Deployment branches and tags**, choose **Selected branches and tags**, and add `main`.
4. Add the environment secret `GEMINI_API_KEY`. Do not add it as a repository secret, which any workflow could read.

To record:

1. Under **Actions**, open **Record the HolmesGPT example**, run it on `main`, and approve the run.
2. The job creates the cluster and the incident, runs HolmesGPT, checks the recording, deletes the cluster, and replays the recording without the key. It then pushes the recording to a new branch, and links to it in the summary.
3. Read the recording, and open a pull request.

In a public repository, the log, the recording that the job stores as an artifact, and the branch are public before you review them. They hold pod names, addresses, and logs from the temporary cluster. `check_recording.py` stops the job if the recording holds a credential of the cluster, has no data from the cluster, ends with a failed model call, or has an answer that does not name the memory problem.

The model can choose other tools each time, so each recording is different.

## Record on your computer

You also need Docker, [kind](https://kind.sigs.k8s.io/), `kubectl`, and `jq`.

```bash
cd examples/holmesgpt

# 1. Create the cluster and the incident. This takes a few minutes.
python incident.py start

# 2. Run HolmesGPT with Gemini. Writes runs/live.json, which Git ignores.
export GEMINI_API_KEY="your-gemini-api-key"
python holmes_agent.py
unset GEMINI_API_KEY

# 3. Freeze the run and check it. Read the file before you commit it.
freezereplay freeze
python check_recording.py runs/live.json frozen/k8s-checkout-oom.json --kubeconfig runs/kubeconfig

# 4. Delete the cluster, and replay without it.
python incident.py delete
freezereplay check
```

The credentials of the temporary cluster are in `runs/kubeconfig`. A live run uses only that file, so it cannot read another cluster that you have access to.

## See a check fail

Change `SYSTEM_PROMPT` in `holmes_agent.py` and run the check again. It stops at the first model call and shows the changed text.

Then undo that and remove a toolset in `kubernetes_toolsets`. Tool definitions are compared after the replay, so this time the agent runs to the end before the check fails with the changed field.

## How the adapter works

- `adapter.py` has two subclasses of HolmesGPT classes:
  - `FreezeReplayLLM` passes the `litellm` module through `freezereplay.litellm.wrap`, which records each model call and answers it during a check. HolmesGPT lets a tracer replace the module, so the adapter gives it a tracer that does only this.
  - `FreezeReplayToolCallingLLM` records an `execute_tool <name>` span for each tool call. During a check, it returns the recorded `StructuredToolResult`.
- `holmes_agent.py` is the entry point for the live run and for `freezereplay check`. HolmesGPT's tools run shell commands that the model writes a part of, so a live run removes the API keys, and all other environment variables that the tools do not need.

HolmesGPT normally runs the tool calls of one model response in parallel. The adapter replaces its thread pool with a single worker, so tool calls run one at a time, in the order the model asked for them. This keeps the order of tool messages the same in every run.

The adapter overrides private parts of HolmesGPT, so `requirements.txt` pins the exact version. It also uses `use_session` from `freezereplay.replay`, which is not part of the [public API](../../docs/guide.md#public-api) and can change without notice.

## Environment variables

All are optional, except that a live run needs an API key.

| Variable | Default | Use |
| --- | --- | --- |
| `HOLMES_MODEL` | `gemini/gemini-3.5-flash-lite` | The LiteLLM model name. A check fails if it differs from the recording |
| `HOLMES_PROVIDER` | `google` | The value of `gen_ai.provider.name`. It also selects the API key, so set it to match the model: `google`, `openai`, or `anthropic` |
| `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` | not set | The key for the provider. Needed only for a live run |
| `HOLMES_API_BASE` | not set | Another address for the model API. The tests use it for the stand-in |
| `HOLMES_MAX_RPM` | `10` | The most live model requests per minute. `0` removes the limit |

## Tests

```bash
pip install pytest
pytest examples/holmesgpt/tests          # needs jq, no key and no cluster
pytest examples/holmesgpt/cluster_tests  # creates and deletes a cluster, and needs no key
```

CI runs the first group for every pull request, and the second for pull requests that change the example.
