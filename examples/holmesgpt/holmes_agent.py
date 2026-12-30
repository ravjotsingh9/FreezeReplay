"""Run HolmesGPT with FreezeReplay recording and deterministic offline replay."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Avoid outbound HTTP lookups for LiteLLM's pricing map during offline replay.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
# HolmesGPT limits the address space of its tools. On Linux, kubectl cannot start with the default limit.
os.environ.setdefault("TOOL_MEMORY_LIMIT_MB", "16384")

from adapter import FreezeReplayLLM, FreezeReplayToolCallingLLM, take_api_keys
from cases import CASES, CASES_BY_TASK
from holmes.core.tools import Toolset, ToolsetStatusEnum
from holmes.core.tools_utils.tool_executor import ToolExecutor
from holmes.plugins.toolsets import THIS_DIR as HOLMESGPT_TOOLSETS
from holmes.plugins.toolsets import load_toolsets_from_file
from holmes.plugins.toolsets.kubernetes_logs import KubernetesLogsToolset
from incident import KUBECONFIG

import freezereplay
from freezereplay.replay import active_session

MODEL = os.environ.get("HOLMES_MODEL", "gemini/gemini-3.5-flash-lite")
PROVIDER = os.environ.get("HOLMES_PROVIDER", "google")
_raw_max_rpm = int(os.environ.get("HOLMES_MAX_RPM", "10"))
MAX_RPM: int | None = _raw_max_rpm if _raw_max_rpm > 0 else None

# Fixed prompt (no wall-clock timestamps) so replay remains deterministic across days.
SYSTEM_PROMPT = (
    "You are HolmesGPT, an SRE incident investigation agent. "
    "Use your tools to find the root cause in the cluster. Do not guess, and do not stop at the first symptom: "
    "find out what changed and why it fails. "
    "Then state the root cause, the evidence for it, and how to fix it."
)

API_KEY = take_api_keys(PROVIDER, MODEL)
API_BASE = os.environ.get("HOLMES_API_BASE")
# What the tools of a live run can see. They run shell commands that the model writes a part of, so nothing else.
TOOL_VARIABLES = {"PATH", "HOME", "TMPDIR", "LANG", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"}
LIVE_RUN_OUT = Path(__file__).resolve().parent / "runs" / "live.json"


def kubernetes_toolsets() -> list[Toolset]:
    """HolmesGPT's own ``kubernetes/core`` and ``kubernetes/logs`` toolsets. They only read."""
    built_in = load_toolsets_from_file(os.path.join(HOLMESGPT_TOOLSETS, "kubernetes.yaml"))
    toolsets = [toolset for toolset in built_in if toolset.name == "kubernetes/core"] + [KubernetesLogsToolset()]
    for toolset in toolsets:
        if active_session() is None:
            toolset.check_prerequisites(silent=True)
            if toolset.status != ToolsetStatusEnum.ENABLED:
                raise RuntimeError(f"HolmesGPT cannot use {toolset.name}: {toolset.error}")
        else:
            # A check never runs the tools, so it does not need kubectl.
            toolset.status = ToolsetStatusEnum.ENABLED
    return toolsets


def protect_live_run() -> None:
    """Let the tools reach only the temporary cluster, and hide the other environment variables from them."""
    if not KUBECONFIG.exists():
        raise RuntimeError("There is no temporary cluster. Run `python incident.py start` first.")
    for name in set(os.environ) - TOOL_VARIABLES:
        del os.environ[name]
    os.environ["KUBECONFIG"] = str(KUBECONFIG)


def build_agent() -> FreezeReplayToolCallingLLM:
    if active_session() is None:
        protect_live_run()
    llm = FreezeReplayLLM(
        model=MODEL,
        provider=PROVIDER,
        api_key=API_KEY,
        api_base=API_BASE,
        max_requests_per_minute=MAX_RPM,
    )
    tool_executor = ToolExecutor(kubernetes_toolsets())
    return FreezeReplayToolCallingLLM(
        tool_executor=tool_executor,
        max_steps=15,
        llm=llm,
        tool_results_dir=None,
    )


@freezereplay.agent("holmesgpt")
def run_agent(task: dict) -> str:
    # Not the prompt in the recording, so that a check notices a changed prompt.
    prompt = CASES_BY_TASK[task["id"]].prompt
    ai = build_agent()
    result = ai.call(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
    )
    return result.result or ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Investigate an incident, and record the run.")
    parser.add_argument("case", nargs="?", choices=CASES, default="checkout-oom", help="the incident in the cluster")
    case = CASES[parser.parse_args().case]
    task = {"id": case.task_id, "prompt": case.prompt}
    with freezereplay.record_run() as exporter:
        answer = run_agent(task)
    out_path = freezereplay.write_run(exporter.spans, task, answer, LIVE_RUN_OUT)
    print("wrote:", out_path)
    print("\n--- Final RCA ---\n")
    print(answer)
