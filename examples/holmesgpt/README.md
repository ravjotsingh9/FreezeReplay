# HolmesGPT example

This example records and replays [HolmesGPT](https://github.com/HolmesGPT/holmesgpt), an open-source SRE agent, without changing its source. It shows how to connect an agent that calls models through LiteLLM and has its own tool runner.

HolmesGPT investigates a real incident in a small Kubernetes cluster: a new version of `checkout-api` in `prod` is in `CrashLoopBackOff`, because it loads too much into memory. The agent uses HolmesGPT's own `kubernetes/core` and `kubernetes/logs` tools, which only read. The prompt names neither the tools nor the cause.

The recording was made with live Gemini by the [manual job](#record-on-github). It has eight model calls and seven tool calls. Replaying it needs no API key, no cluster, and no `kubectl`.

## Cases

Other incidents come from [SREGym](https://github.com/SREGym/SREGym) (MIT license), a set of ready-made problems for SRE agents. They run in its hotel reservation application, and only the investigation is recorded, not a repair. Each case has its prompt and its answer check in `cases.py`.

| Case | Alert | Cause | SREGym problem |
| --- | --- | --- | --- |
| `checkout-oom` | Pods are in `CrashLoopBackOff` | The new version loads too much into memory | none, made by `incident.py` |
| `sregym-memory-quota` | A deployment has no available pods | A quota rejects pods that do not declare their memory | `namespace_memory_limit` |
| `sregym-wrong-pods` | Requests to a service fail | The service also selects the pods of another deployment | `service_wrong_pod_selection_hotel_reservation` |
| `sregym-stuck-jobs` | Jobs do not complete | A sidecar in each job never exits | `cronjob_sidecar_blocks_completion_hotel_reservation` |

A case has a recording when `frozen/` has a file for it.

To add a case:

1. Describe it in `cases.py`. The prompt gives only what an engineer on call would see.
2. Add its agent config to `agents/`, and its name to the choices in `record-holmesgpt.yml`.
3. Add its words and a right answer to `tests/test_cases.py`, and list it there under `NOT_RECORDED_YET`.
4. Look in the cluster for names that give the fault away. `incident.py` deletes the `sregym` namespace. Some other names, such as those of images and roles, still show that the application comes from SREGym, but not which fault it has.
5. After the change is on `main`, record the case, remove it from `NOT_RECORDED_YET`, and open a pull request with the recording.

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

The output is `PASS (15 calls, 0 drifts)`. To replay another case, give its config from `agents/`. CI replays every recording for every pull request.

## Record on GitHub

The workflow [`record-holmesgpt.yml`](../../.github/workflows/record-holmesgpt.yml) records the example with live Gemini. Only the owner of the repository can run it.

One-time setup, in the settings of the repository:

1. Under **Environments**, create `holmesgpt-recording`.
2. Turn on **Required reviewers**, and add only the owner. Leave **Prevent self-review** off.
3. Under **Deployment branches and tags**, choose **Selected branches and tags**, and add `main`.
4. Add the environment secret `GEMINI_API_KEY`. Do not add it as a repository secret, which any workflow could read.

To record:

1. Under **Actions**, open **Record the HolmesGPT example**, choose a case, run it on `main`, and approve the run.
2. The job creates the cluster and the incident, runs HolmesGPT, checks the recording, deletes the cluster, and replays the recording without the key. It then pushes the recording to a new branch, and links to it in the summary.
3. Read the recording, and open a pull request.

In a public repository, the log, the recording that the job stores as an artifact, and the branch are public before you review them. They hold pod names, addresses, and logs from the temporary cluster. `check_recording.py` stops the job if the recording holds a credential of the cluster, has no data from the cluster, ends with a failed model call, or has an answer that does not name the cause of its case. This finds the usual words, not their meaning, so read the answer too.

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

For another case, give its name to `incident.py start` and `holmes_agent.py`, its config from `agents/` to `freezereplay freeze` and `freezereplay check` with `--agent-config`, and its file in `frozen/` to `check_recording.py`. SREGym also needs Git, [uv](https://docs.astral.sh/uv/), and Helm 4. On Linux, it needs [more inotify limits](https://github.com/SREGym/SREGym/blob/main/kind/README.md#linux-and-wsl2-host-settings) too. `incident.py` downloads SREGym at a fixed commit, and does not give it your API keys.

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
