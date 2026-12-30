"""A local HTTP server that answers like the Gemini API, for tests that must not call a live model.

It asks for three tool calls, one of them with a pod name from an earlier result. Its last answer repeats what the
tools returned, so an answer that names the memory problem shows that the tools read the cluster.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

PODS = '.items[] | "\\(.metadata.name) \\(.status.containerStatuses[0].lastState.terminated.reason // "healthy")"'
EVENTS = ".items[] | {reason, message, object: .involvedObject.name}"


def _query(kind: str, jq_expr: str, **args: str) -> dict[str, Any]:
    return {"functionCall": {"name": "kubernetes_jq_query", "args": _args(kind=kind, jq_expr=jq_expr, **args)}}


def _args(**args: str) -> dict[str, str]:
    return {"namespace": "prod", **args}


def _answer_for_sregym(seen: str) -> list[dict[str, Any]]:
    if seen == "[]":
        return [_query("events", EVENTS, namespace="hotel-reservation")]
    quota = re.search(r"failed quota: [\w-]+: must specify memory", seen)
    found = quota[0] if quota else "nothing"
    return [{"text": f"Stand-in answer, not written by a model. An event of the search pods says: {found}."}]


def answer(request: dict[str, Any]) -> list[dict[str, Any]]:
    """The parts of the next model message."""
    # LiteLLM writes this field in snake case, which the Gemini API also takes.
    seen = json.dumps([part for turn in request["contents"] for part in turn["parts"] if "function_response" in part])
    if "hotel-reservation" in json.dumps(request["contents"][0]):
        return _answer_for_sregym(seen)
    if seen == "[]":
        return [_query("pods", PODS), _query("events", EVENTS)]
    killed = re.search(r"(checkout-api-[a-z0-9-]+) OOMKilled", seen)
    if killed is None:
        return [{"text": "Stand-in answer: no container was killed."}]
    if "fetch_pod_logs" not in seen:
        return [{"functionCall": {"name": "fetch_pod_logs", "args": _args(pod_name=killed[1])}}]
    logs = re.findall(r"loaded \d+ of \d+ products", seen)
    return [
        {
            "text": f"Stand-in answer, not written by a model: {killed[1]} was OOMKilled because it ran out of memory. "
            f"Its log ends with: {logs[-1] if logs else 'nothing'}."
        }
    ]


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = {
            "candidates": [
                {"index": 0, "finishReason": "STOP", "content": {"role": "model", "parts": answer(request)}},
            ],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110},
            "modelVersion": "local-stand-in",
            "responseId": f"stand-in-{len(request['contents'])}",
        }
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@contextmanager
def gemini_stand_in() -> Iterator[str]:
    """Run the server, and give the address to use in place of the Gemini API."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
