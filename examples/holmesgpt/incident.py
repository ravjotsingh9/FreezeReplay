"""Make a real incident in a temporary Kubernetes cluster, and delete the cluster again.

``python incident.py start`` deploys a version of ``checkout-api`` that works, and then one that runs out of memory.
It returns when Kubernetes reports that. Needs Docker, kind, and kubectl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent
MANIFESTS = EXAMPLE / "incident"
CLUSTER = "freezereplay-holmesgpt"
# Its own file, so that neither this script nor the agent can use another cluster of yours.
KUBECONFIG = EXAMPLE / "runs" / "kubeconfig"
VERSIONS = ("v2.13.4", "v2.14.0")


class IncidentError(Exception):
    """The incident could not be made."""


def _run(*command: str | Path) -> str:
    """Run a command, and return what it prints. Its errors go to the terminal."""
    try:
        return subprocess.run([str(part) for part in command], check=True, stdout=subprocess.PIPE, text=True).stdout
    except FileNotFoundError:
        raise IncidentError(f"{command[0]} is not installed") from None
    except subprocess.CalledProcessError as error:
        raise IncidentError(f"`{' '.join(error.cmd)}` failed with exit code {error.returncode}") from None


def _kubectl(*args: str | Path) -> str:
    return _run("kubectl", "--kubeconfig", KUBECONFIG, *args)


def start(timeout: float) -> str:
    """Create the cluster and the incident. Returns the name of a pod that was killed."""
    KUBECONFIG.parent.mkdir(exist_ok=True)
    _run("kind", "create", "cluster", "--name", CLUSTER, "--kubeconfig", KUBECONFIG, "--wait", "120s")
    images = [f"checkout-api:{version}" for version in VERSIONS]
    for version, image in zip(VERSIONS, images, strict=True):
        _run("docker", "build", "--quiet", "--build-arg", f"VERSION={version}", "--tag", image, MANIFESTS)
    _run("kind", "load", "docker-image", *images, "--name", CLUSTER)
    _kubectl("apply", "-f", MANIFESTS / "release-1.yaml")
    _kubectl("rollout", "status", "deployment/checkout-api", "-n", "prod", "--timeout", "120s")
    _kubectl("apply", "-f", MANIFESTS / "release-2.yaml")
    return _wait_until_killed(timeout)


def _wait_until_killed(timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while True:
        pods = json.loads(_kubectl("get", "pods", "-n", "prod", "-l", "app=checkout-api", "-o", "json"))["items"]
        states = {pod["metadata"]["name"]: pod["status"].get("containerStatuses", []) for pod in pods}
        for name, containers in states.items():
            if any(_last_reason(container) == "OOMKilled" for container in containers):
                return name
        if time.monotonic() >= deadline:
            raise IncidentError(
                f"no checkout-api pod was OOMKilled within {timeout:g} seconds. Pods: {json.dumps(states)}"
            )
        time.sleep(1)


def _last_reason(container: dict) -> str | None:
    return container.get("lastState", {}).get("terminated", {}).get("reason")


def delete() -> None:
    _run("kind", "delete", "cluster", "--name", CLUSTER, "--kubeconfig", KUBECONFIG)
    KUBECONFIG.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    starter = commands.add_parser("start", help="create the cluster and the incident")
    starter.add_argument("--timeout", type=float, default=180, help="seconds to wait for the pod to be killed")
    commands.add_parser("delete", help="delete the cluster")
    args = parser.parse_args()
    try:
        if args.command == "start":
            print(f"{start(args.timeout)} was OOMKilled. The cluster is ready.")
        else:
            delete()
    except IncidentError as error:
        print(f"incident.py: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
