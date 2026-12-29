"""The committed demo recording catches a change in the demo agent, as CI uses it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import refund_agent as demo

from freezereplay.cli import main as freezereplay_main
from tests.helpers import DEMO_CONFIG as CONFIG
from tests.helpers import ROOT, gate


def _gate(tmp_path: Path) -> int:
    """Check the imported demo module, so that a test can change it first."""
    return gate(CONFIG.parent / "frozen" / "refund-1842.json", tmp_path)


def test_unchanged_demo_agent_passes(tmp_path: Path, capsys) -> None:
    replay_path = tmp_path / "replay.json"
    assert freezereplay_main(["check", "--json", "--agent-config", str(CONFIG), "--out", str(replay_path)]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["verdict"] == "pass"
    assert verdict["compare"]["drifts"] == []
    assert verdict["allowed"] == []
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    root = replay["trace"]["roots"][0]
    assert root["children"][0]["attributes"]["gen_ai.provider.name"] == "freezereplay.mock"
    assert root["children"][2]["attributes"]["gen_ai.provider.name"] == "freezereplay.mock"
    assert _gate(tmp_path) == 0


def test_changed_prompt_fails(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(demo, "SYSTEM_PROMPT", demo.SYSTEM_PROMPT + " Be brief.")
    assert _gate(tmp_path) == 1


@pytest.mark.parametrize("change", ["skip the tool", "wrong order"])
def test_changed_tool_use_fails(change: str, tmp_path: Path, monkeypatch) -> None:
    original = demo.lookup_order

    def changed(order_id: str) -> dict:
        if change == "skip the tool":
            return {"found": True}
        return original(order_id="9999")

    monkeypatch.setitem(demo.TOOLS, "lookup_order", changed)
    assert _gate(tmp_path) == 1


def test_ci_checks_the_committed_recording() -> None:
    workflow = (ROOT / ".github" / "workflows" / "freezereplay-check.yml").read_text(encoding="utf-8")
    assert "check --agent-config examples/refund/freezereplay.agent.yaml" in workflow
    assert "freezereplay.freeze" not in workflow and "--self-replay" not in workflow
