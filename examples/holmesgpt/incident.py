"""Make a real incident in a temporary Kubernetes cluster, and delete the cluster again.

``python incident.py start`` deploys a version of ``checkout-api`` that works, and then one that runs out of memory.
``python incident.py start <case>`` lets SREGym make another incident. Both return when the fault can be seen.
Needs Docker, kind, and kubectl. SREGym also needs Git, uv, and Helm 4.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from cases import CASES, SREGYM_COMMIT, Case

EXAMPLE = Path(__file__).resolve().parent
MANIFESTS = EXAMPLE / "incident"
CLUSTER = "freezereplay-holmesgpt"
# Its own file, so that neither this script nor the agent can use another cluster of yours.
KUBECONFIG = EXAMPLE / "runs" / "kubeconfig"
VERSIONS = ("v2.13.4", "v2.14.0")
SREGYM = "https://github.com/SREGym/SREGym"
# What SREGym can see of the environment. It runs the code of many packages, so no API key.
SREGYM_VARIABLES = ("PATH", "HOME", "TMPDIR", "LANG", "DOCKER_HOST", "SSL_CERT_FILE")


class IncidentError(Exception):
    """The incident could not be made."""


def _run(*command: str | Path, show: bool = False, **options: Any) -> str:
    """Run a command, and return what it prints, or show it. Its errors go to the terminal."""
    output = None if show else subprocess.PIPE
    try:
        return subprocess.run([str(part) for part in command], check=True, stdout=output, text=True, **options).stdout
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


def start_with_sregym(name: str, case: Case, timeout: float) -> None:
    """Create SREGym's own cluster, and let it deploy its application and make the fault."""
    KUBECONFIG.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "sregym"
        source.mkdir()
        # The commit also pins its submodule and, in uv.lock, its packages.
        _run("git", "init", "--quiet", cwd=source)
        _run("git", "fetch", "--quiet", "--depth", "1", SREGYM, SREGYM_COMMIT, cwd=source)
        _run("git", "checkout", "--quiet", "FETCH_HEAD", cwd=source)
        _run("git", "submodule", "update", "--quiet", "--init", "--depth", "1", cwd=source)
        env = {variable: os.environ[variable] for variable in SREGYM_VARIABLES if variable in os.environ}
        env |= {"KUBECONFIG": str(KUBECONFIG), "KIND_CLUSTER_NAME": CLUSTER, "SREGYM_CACHE_DIR": f"{folder}/cache"}
        env |= {"API_BIND_HOST": "127.0.0.1"}
        # Leaves the Helm settings of the user alone.
        env |= {f"HELM_{kind}_HOME": f"{folder}/helm/{kind.lower()}" for kind in ("CACHE", "CONFIG", "DATA")}
        _run("bash", "kind/setup_kind_cluster.sh", cwd=source, env=env, show=True)
        make_fault = ("main.py", "--use-external-harness", "--profile", "svelte", "--problem", case.problem)
        _run_and_stop_the_rest("uv", "run", "--frozen", "--no-dev", *make_fault, cwd=source, env=env)
    _wait_until_visible(name, case, timeout)
    # Holds a server for the agents that SREGym runs, and its name would tell the agent that this is a test.
    _kubectl("delete", "namespace", "sregym", "--ignore-not-found")


def _run_and_stop_the_rest(*command: str, cwd: Path, env: dict[str, str]) -> None:
    """Run a command, and stop the processes that it leaves. SREGym leaves a ``kubectl port-forward``."""
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)
    except FileNotFoundError:
        raise IncidentError(f"{command[0]} is not installed") from None
    try:
        code = process.wait()
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGTERM)
    if code:
        raise IncidentError(f"`{' '.join(command)}` failed with exit code {code}")


def _wait_until_visible(name: str, case: Case, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not re.search(case.symptom_pattern, shown := _kubectl(*case.symptom)):
        if time.monotonic() >= deadline:
            raise IncidentError(
                f"the fault of {name} could not be seen within {timeout:g} seconds. "
                f"`kubectl {' '.join(case.symptom)}` prints: {shown or 'nothing'}"
            )
        time.sleep(1)


def delete() -> None:
    _run("kind", "delete", "cluster", "--name", CLUSTER, "--kubeconfig", KUBECONFIG)
    KUBECONFIG.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    starter = commands.add_parser("start", help="create the cluster and the incident")
    starter.add_argument("case", nargs="?", choices=CASES, default="checkout-oom", help="the incident to make")
    starter.add_argument("--timeout", type=float, default=180, help="seconds to wait until the fault can be seen")
    commands.add_parser("delete", help="delete the cluster")
    args = parser.parse_args()
    try:
        if args.command == "start" and CASES[args.case].problem:
            start_with_sregym(args.case, CASES[args.case], args.timeout)
            print(f"The fault of {args.case} can be seen. The cluster is ready.")
        elif args.command == "start":
            print(f"{start(args.timeout)} was OOMKilled. The cluster is ready.")
        else:
            delete()
    except IncidentError as error:
        print(f"incident.py: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
