"""Deterministic local Kubernetes SRE toolset built with HolmesGPT's Tool API.

This simulates a realistic ``checkout-api`` OOMKilled / CrashLoopBackOff incident
so you can record a live HolmesGPT investigation with only ``GEMINI_API_KEY`` and
no live Kubernetes cluster.
"""

from __future__ import annotations

from typing import Any

from holmes.core.tools import (
    StructuredToolResult,
    StructuredToolResultStatus,
    Tool,
    ToolInvokeContext,
    ToolParameter,
    Toolset,
    ToolsetStatusEnum,
)

_POD_STATUS_DATA = {
    "namespace": "prod",
    "service": "checkout-api",
    "pods": [
        {
            "name": "checkout-api-7d9f8c6b4-x2k9p",
            "phase": "Running",
            "ready": False,
            "restarts": 6,
            "state": "CrashLoopBackOff",
            "last_termination": {
                "reason": "OOMKilled",
                "exit_code": 137,
                "finished_at": "2026-12-29T16:58:12Z",
            },
            "resources": {
                "memory_request": "128Mi",
                "memory_limit": "256Mi",
            },
            "image": "registry.internal/checkout-api:v2.14.0",
        },
        {
            "name": "checkout-api-7d9f8c6b4-m9q4t",
            "phase": "Running",
            "ready": False,
            "restarts": 5,
            "state": "CrashLoopBackOff",
            "last_termination": {
                "reason": "OOMKilled",
                "exit_code": 137,
                "finished_at": "2026-12-29T16:57:49Z",
            },
            "resources": {
                "memory_request": "128Mi",
                "memory_limit": "256Mi",
            },
            "image": "registry.internal/checkout-api:v2.14.0",
        },
    ],
}

_POD_LOGS_DATA = "\n".join(
    [
        "2026-12-29T16:58:02Z INFO  server: starting checkout-api v2.14.0",
        "2026-12-29T16:58:03Z INFO  config: PRELOAD_FULL_CATALOG_CACHE=true",
        "2026-12-29T16:58:04Z INFO  cache: warming full product catalog (480,000 SKUs)",
        "2026-12-29T16:58:08Z WARN  memory: heap usage at 198Mi / 256Mi (77%)",
        "2026-12-29T16:58:11Z WARN  memory: heap usage at 249Mi / 256Mi (97%)",
        "2026-12-29T16:58:12Z FATAL runtime: process killed by cgroup OOM killer (signal 9, exit code 137)",
    ]
)

_DEPLOYMENTS_DATA = {
    "namespace": "prod",
    "service": "checkout-api",
    "revisions": [
        {
            "revision": 42,
            "deployed_at": "2026-12-29T16:36:00Z",
            "age_minutes": 22,
            "image": "registry.internal/checkout-api:v2.14.0",
            "summary": "Enable PRELOAD_FULL_CATALOG_CACHE=true to reduce cold-start latency",
            "memory_limit": "256Mi",
        },
        {
            "revision": 41,
            "deployed_at": "2026-12-27T14:10:00Z",
            "age_minutes": 3048,
            "image": "registry.internal/checkout-api:v2.13.4",
            "summary": "Previous healthy release (lazy LRU catalog cache capped at 64Mi)",
            "memory_limit": "256Mi",
        },
    ],
}


class GetPodStatusTool(Tool):
    name: str = "get_pod_status"
    description: str = "Return Kubernetes pod health, restart counts, resource limits, and termination reasons."
    parameters: dict[str, ToolParameter] = {
        "namespace": ToolParameter(description="Kubernetes namespace, e.g. 'prod'.", type="string", required=True),
        "service": ToolParameter(
            description="Service or deployment name, e.g. 'checkout-api'.", type="string", required=True
        ),
    }

    def get_parameterized_one_liner(self, params: dict[str, Any]) -> str:
        return f"get pod status for {params.get('namespace')}/{params.get('service')}"

    def _invoke(self, params: dict[str, Any], context: ToolInvokeContext) -> StructuredToolResult:
        if params.get("namespace") == "prod" and params.get("service") == "checkout-api":
            return StructuredToolResult(
                status=StructuredToolResultStatus.SUCCESS,
                data=_POD_STATUS_DATA,
                params=params,
            )
        return StructuredToolResult(
            status=StructuredToolResultStatus.NO_DATA,
            data={"message": f"No pods found for {params.get('namespace')}/{params.get('service')}"},
            params=params,
        )


class GetPodLogsTool(Tool):
    name: str = "get_pod_logs"
    description: str = "Fetch recent container logs (including previous crashed instance) for a Kubernetes pod."
    parameters: dict[str, ToolParameter] = {
        "namespace": ToolParameter(description="Kubernetes namespace, e.g. 'prod'.", type="string", required=True),
        "pod_name": ToolParameter(
            description="Full pod name, or service prefix like 'checkout-api'.", type="string", required=True
        ),
    }

    def get_parameterized_one_liner(self, params: dict[str, Any]) -> str:
        return f"get logs for {params.get('namespace')}/{params.get('pod_name')}"

    def _invoke(self, params: dict[str, Any], context: ToolInvokeContext) -> StructuredToolResult:
        pod_name = str(params.get("pod_name") or "")
        if params.get("namespace") == "prod" and "checkout-api" in pod_name:
            return StructuredToolResult(
                status=StructuredToolResultStatus.SUCCESS,
                data=_POD_LOGS_DATA,
                params=params,
            )
        return StructuredToolResult(
            status=StructuredToolResultStatus.NO_DATA,
            data={"message": f"No logs found for {params.get('namespace')}/{pod_name}"},
            params=params,
        )


class GetRecentDeploymentsTool(Tool):
    name: str = "get_recent_deployments"
    description: str = "List recent rollout revisions, image tags, config changes, and memory limits for a service."
    parameters: dict[str, ToolParameter] = {
        "namespace": ToolParameter(description="Kubernetes namespace, e.g. 'prod'.", type="string", required=True),
        "service": ToolParameter(
            description="Service or deployment name, e.g. 'checkout-api'.", type="string", required=True
        ),
    }

    def get_parameterized_one_liner(self, params: dict[str, Any]) -> str:
        return f"get recent deployments for {params.get('namespace')}/{params.get('service')}"

    def _invoke(self, params: dict[str, Any], context: ToolInvokeContext) -> StructuredToolResult:
        if params.get("namespace") == "prod" and params.get("service") == "checkout-api":
            return StructuredToolResult(
                status=StructuredToolResultStatus.SUCCESS,
                data=_DEPLOYMENTS_DATA,
                params=params,
            )
        return StructuredToolResult(
            status=StructuredToolResultStatus.NO_DATA,
            data={"message": f"No deployment history found for {params.get('namespace')}/{params.get('service')}"},
            params=params,
        )


def build_sre_toolset() -> Toolset:
    """Create the enabled local Kubernetes SRE toolset for HolmesGPT."""
    return Toolset(
        name="local_k8s_sre",
        description="Simulated read-only Kubernetes observability tools for offline SRE incident demos.",
        tools=[GetPodStatusTool(), GetPodLogsTool(), GetRecentDeploymentsTool()],
        status=ToolsetStatusEnum.ENABLED,
    )
