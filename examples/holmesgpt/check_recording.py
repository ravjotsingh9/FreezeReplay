"""Refuse a new recording that does not show a real investigation, or that holds a credential of the cluster.

``python check_recording.py runs/live.json [other files] [--kubeconfig runs/kubeconfig]``

The first file is the run that ``holmes_agent.py`` wrote. A frozen run leaves failed model calls out, so it cannot be
checked for them. All files are searched for credentials.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

QUERY_TOOLS = {"kubernetes_jq_query", "kubernetes_tabular_query", "kubernetes_count"}
# Finds the usual words for the problem, not their meaning. The person who reviews the recording reads the answer.
MEMORY_PROBLEM = re.compile(
    r"\bOOM|out[ -]?of[ -]?memory|memory limit|(more|insufficient|exceed\w*|exhaust\w*)\b[^.]{0,40}\bmemory",
    re.IGNORECASE,
)
CREDENTIAL_FIELDS = ("client-certificate-data", "client-key-data", "token", "password")
TOKEN = re.compile(r"eyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{8,}|PRIVATE KEY-----")


def _spans(nodes: list[dict[str, Any]], operation: str) -> Iterator[dict[str, Any]]:
    for node in nodes:
        if (node.get("attributes") or {}).get("gen_ai.operation.name") == operation:
            yield node
        yield from _spans(node.get("children") or [], operation)


def _read_the_cluster(call: dict[str, Any]) -> bool:
    """Whether a tool call returned something from the cluster."""
    name = call["attributes"].get("gen_ai.tool.name")
    result = json.loads(call["attributes"].get("gen_ai.tool.call.result") or "{}")
    if name not in QUERY_TOOLS | {"fetch_pod_logs"} or result.get("status") != "success":
        return False
    if name == "fetch_pod_logs":
        return bool(result.get("data"))
    # These tools succeed even when kubectl cannot reach the cluster. Their data then holds only the error.
    try:
        data = json.loads(result["data"])
    except (TypeError, ValueError):
        return False
    return bool(data.get("matches_found") or data.get("count"))


def _run_problems(run: dict[str, Any]) -> Iterator[str]:
    roots = run["trace"]["roots"]
    if not any(_read_the_cluster(call) for call in _spans(roots, "execute_tool")):
        yield "it has no tool call that read the cluster"
    model_calls = list(_spans(roots, "chat"))
    if not model_calls or model_calls[-1]["status"] == "ERROR":
        yield "its last model call failed"
    if not MEMORY_PROBLEM.search(run["final_answer"] or ""):
        yield "its answer does not name the memory problem"


def _credentials(kubeconfig: Path) -> Iterator[tuple[str, str]]:
    """The secret values of a kubeconfig, as they are stored and decoded, one line at a time."""
    config = yaml.safe_load(kubeconfig.read_text(encoding="utf-8")) or {}
    for entry in config.get("users") or []:
        for field in CREDENTIAL_FIELDS:
            stored = (entry.get("user") or {}).get(field)
            if not stored:
                continue
            yield field, stored
            if field.endswith("-data"):
                try:
                    decoded = base64.b64decode(stored, validate=True).decode()
                except (binascii.Error, UnicodeDecodeError):
                    continue
                # The BEGIN and END lines are the same in every certificate.
                yield from ((field, line) for line in decoded.splitlines() if line and not line.startswith("-----"))


def _credential_problems(texts: dict[str, str], kubeconfig: Path | None) -> Iterator[str]:
    """Names what was found and where, but never the value."""
    credentials = list(_credentials(kubeconfig)) if kubeconfig else []
    if kubeconfig and not credentials:
        yield f"{kubeconfig} has no credentials to look for"
    for name, text in texts.items():
        for field in dict.fromkeys(field for field, value in credentials if value in text):
            yield f"{name} holds the {field} of the cluster"
        if TOKEN.search(text):
            yield f"{name} holds a token or a private key"


def main() -> int:
    parser = argparse.ArgumentParser(description="Refuse a new recording that is not fit to publish.")
    parser.add_argument("run", type=Path, help="the run that holmes_agent.py wrote")
    parser.add_argument("others", type=Path, nargs="*", help="more files to search for credentials")
    parser.add_argument("--kubeconfig", type=Path, help="look for the credentials in this file")
    args = parser.parse_args()
    try:
        texts = {str(path): path.read_text(encoding="utf-8") for path in (args.run, *args.others)}
        problems = [*_run_problems(json.loads(texts[str(args.run)])), *_credential_problems(texts, args.kubeconfig)]
    except OSError as error:
        problems = [f"cannot read {error.filename}: {error.strerror}"]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        # Not the text of the error, which can hold a part of the file.
        problems = [f"a file does not have the expected form ({type(error).__name__})"]
    for problem in problems:
        print(f"refused: {problem}", file=sys.stderr)
    if not problems:
        print("The recording is fit to publish. Read it before you merge it.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
