"""Run HolmesGPT with FreezeReplay recording and deterministic offline replay."""

from __future__ import annotations

import os
from pathlib import Path

# Avoid outbound HTTP lookups for LiteLLM's pricing map during offline replay.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from adapter import FreezeReplayLLM, FreezeReplayToolCallingLLM
from holmes.core.tools_utils.tool_executor import ToolExecutor
from sre_tools import build_sre_toolset

import freezereplay

TASK = {
    "id": "k8s-checkout-oom",
    "prompt": (
        "Alert: checkout-api pods in prod are in CrashLoopBackOff. "
        "Investigate the root cause using your tools and recommend a remediation."
    ),
}
MODEL = os.environ.get("HOLMES_MODEL", "gemini/gemini-3.5-flash-lite")
PROVIDER = os.environ.get("HOLMES_PROVIDER", "google")
_raw_max_rpm = int(os.environ.get("HOLMES_MAX_RPM", "10"))
MAX_RPM: int | None = _raw_max_rpm if _raw_max_rpm > 0 else None

# Fixed prompt (no wall-clock timestamps) so replay remains deterministic across days.
SYSTEM_PROMPT = (
    "You are HolmesGPT, an SRE incident investigation agent. "
    "Use the available tools to check pod status, container logs, and recent deployments "
    "before stating your root cause analysis and remediation steps. "
    "Call get_pod_status, get_pod_logs, and get_recent_deployments in parallel when you already know the namespace and service."
)

LIVE_RUN_OUT = Path(__file__).resolve().parent / "runs" / "live.json"


def build_agent() -> FreezeReplayToolCallingLLM:
    llm = FreezeReplayLLM(model=MODEL, provider=PROVIDER, max_requests_per_minute=MAX_RPM)
    tool_executor = ToolExecutor([build_sre_toolset()])
    return FreezeReplayToolCallingLLM(
        tool_executor=tool_executor,
        max_steps=8,
        llm=llm,
        tool_results_dir=None,
    )


@freezereplay.agent("holmesgpt")
def run_agent(task: dict) -> str:
    ai = build_agent()
    result = ai.call(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["prompt"]},
        ]
    )
    return result.result or ""


if __name__ == "__main__":
    with freezereplay.record_run() as exporter:
        answer = run_agent(TASK)
    out_path = freezereplay.write_run(exporter.spans, TASK, answer, LIVE_RUN_OUT)
    print("wrote:", out_path)
    print("\n--- Final RCA ---\n")
    print(answer)
