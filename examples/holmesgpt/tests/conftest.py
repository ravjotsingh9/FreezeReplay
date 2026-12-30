"""Helpers for the tests of the HolmesGPT example. No test here needs an API key, a live model, or a cluster."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLE), str(Path(__file__).parent)]

Run = Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture
def example(tmp_path: Path) -> Path:
    """A copy of the example that a test can change."""
    return Path(
        shutil.copytree(EXAMPLE, tmp_path / "holmesgpt", ignore=shutil.ignore_patterns("runs", "tests", "__pycache__"))
    )


@pytest.fixture
def commands(tmp_path: Path) -> Callable[[str, str], Path]:
    """Put a bash script in place of a command. Returns the file that lists its calls, one per line."""

    def replace(name: str, body: str) -> Path:
        calls = tmp_path / f"{name}.calls"
        calls.touch()
        script = tmp_path / "bin" / name
        script.parent.mkdir(exist_ok=True)
        script.write_text(f'#!/bin/bash\necho "$*" >> "{calls}"\n{body}\n')
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        return calls

    return replace


@pytest.fixture
def run(tmp_path: Path) -> Run:
    """Run Python with the replaced commands first on the path, and with no API key or cluster of the user."""

    def run_python(*args: str | Path, **env: str) -> subprocess.CompletedProcess[str]:
        # PYTHONSAFEPATH would keep a script from importing the files next to it.
        dropped = {"PYTHONSAFEPATH", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
        base = {name: value for name, value in os.environ.items() if name not in dropped}
        base |= {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "KUBECONFIG": str(tmp_path / "none")}
        return subprocess.run(
            [sys.executable, *map(str, args)], env=base | env, cwd=tmp_path, capture_output=True, text=True, timeout=300
        )

    return run_python
