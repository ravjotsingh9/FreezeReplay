"""A live run reads only the temporary cluster, and does not give the API key to the tools."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from conftest import Run
from gemini_stand_in import gemini_stand_in

KEY = "key-for-the-stand-in"
# Answers the queries of the stand-in, and writes down the variables that a tool can read.
KUBECTL = """
env > "$0.env"
case "$*" in
  "version --client"*) ;;
  "api-resources"*) echo "pods po v1 true Pod"; echo "events ev v1 true Event" ;;
  *"/pods?"*)
    echo '{"items": [{"metadata": {"name": "checkout-api-1-a"}, "status": {"containerStatuses":
      [{"lastState": {"terminated": {"reason": "OOMKilled"}}}]}}], "metadata": {}}' ;;
  *"/events?"*) echo '{"items": [], "metadata": {}}' ;;
  "logs"*) echo "[checkout-api-1-a/checkout-api] 2026-01-01T00:00:00Z loaded 10 of 20 products" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


def test_a_live_run_records_what_the_tools_read(
    run: Run, commands: Callable[[str, str], Path], example: Path, tmp_path: Path
) -> None:
    commands("kubectl", KUBECTL)
    kubeconfig = example / "runs" / "kubeconfig"
    kubeconfig.parent.mkdir()
    kubeconfig.write_text("{}")
    with gemini_stand_in() as address:
        result = run(
            example / "holmes_agent.py",
            GEMINI_API_KEY=KEY,
            HOLMES_API_BASE=address,
            HOLMES_MAX_RPM="0",
            OTHER="also-hidden",
        )
    assert result.returncode == 0, result.stderr
    assert "ran out of memory" in result.stdout
    assert "loaded 10 of 20 products" in result.stdout

    seen_by_tools = (tmp_path / "bin" / "kubectl.env").read_text()
    assert f"KUBECONFIG={kubeconfig}" in seen_by_tools
    assert KEY not in seen_by_tools
    assert "also-hidden" not in seen_by_tools
    assert KEY not in (example / "runs" / "live.json").read_text()


def test_a_live_run_stops_without_the_temporary_cluster(
    run: Run, commands: Callable[[str, str], Path], example: Path
) -> None:
    calls = commands("kubectl", "")
    result = run(example / "holmes_agent.py", GEMINI_API_KEY=KEY, HOLMES_API_BASE="http://127.0.0.1:9")
    assert result.returncode != 0
    assert "incident.py start" in result.stderr
    assert calls.read_text() == ""


def test_recording_again_with_check_stops_without_the_temporary_cluster(
    run: Run, commands: Callable[[str, str], Path], example: Path
) -> None:
    calls = commands("kubectl", "")
    config = example / "freezereplay.agent.yaml"
    result = run("-m", "freezereplay", "check", "--update", "--agent-config", config, GEMINI_API_KEY=KEY)
    assert result.returncode != 0
    assert "incident.py start" in result.stderr
    assert calls.read_text() == ""
