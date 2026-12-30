"""The public names listed in docs/guide.md, and the modules they come from."""

from __future__ import annotations

import importlib
import importlib.metadata
import subprocess
import sys

import pytest

import freezereplay
import freezereplay.record

RECORD_HELPERS = ("SCHEMA_VERSION", "attr_value", "record_run", "setup_tracing", "write_run")


def test_package_exports_the_documented_names() -> None:
    assert sorted(freezereplay.__all__) == sorted(
        (*RECORD_HELPERS, "__version__", "agent", "anthropic", "check", "litellm", "openai", "tool")
    )
    for name in RECORD_HELPERS:
        assert getattr(freezereplay, name) is getattr(freezereplay.record, name)
    check_module = importlib.import_module("freezereplay.check")
    tools_module = importlib.import_module("freezereplay.adapters.tools")
    assert freezereplay.check is check_module.check
    assert freezereplay.openai is importlib.import_module("freezereplay.adapters.openai")
    assert freezereplay.anthropic is importlib.import_module("freezereplay.adapters.anthropic")
    assert freezereplay.litellm is importlib.import_module("freezereplay.adapters.litellm")
    assert freezereplay.agent is tools_module.agent
    assert freezereplay.tool is tools_module.tool


def test_importing_package_does_not_require_optional_packages() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, freezereplay; "
                "assert 'pytest' not in sys.modules; "
                "assert 'openai' not in sys.modules; "
                "assert 'anthropic' not in sys.modules; "
                "assert 'litellm' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_supported_submodule_names_import() -> None:
    from freezereplay.record import (  # noqa: F401
        DEFAULT_OUT,
        SCHEMA_VERSION,
        attr_value,
        decode_attribute,
        setup_tracing,
        write_run,
    )
    from freezereplay.redact import RedactionError, Redactor, Rules, load_rules  # noqa: F401


@pytest.mark.parametrize("module", ["freezereplay", "freezereplay.cli"])
def test_commands_start_without_an_import_warning(module: str) -> None:
    """runpy warns if the package import has already loaded the module that ``-m`` runs."""
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", module, "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout.startswith("usage:")


def test_version_reads_package_metadata_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.8.7" if name == "freezereplay" else "")
        reloaded = importlib.reload(freezereplay)
        assert reloaded.__version__ == "9.8.7"

        def missing(name: str) -> str:
            raise importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(importlib.metadata, "version", missing)
        reloaded = importlib.reload(freezereplay)
        assert reloaded.__version__ == "0.0.0+unknown"
    finally:
        monkeypatch.undo()
        importlib.reload(freezereplay)


def test_cli_version_flag_and_subcommands_help() -> None:
    version_result = subprocess.run(
        [sys.executable, "-m", "freezereplay", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert version_result.returncode == 0
    assert version_result.stdout == f"freezereplay {freezereplay.__version__}\n"
    assert version_result.stderr == ""

    help_result = subprocess.run(
        [sys.executable, "-m", "freezereplay", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert help_result.returncode == 0
    assert "--version" in help_result.stdout
    for cmd in ("check", "compare", "freeze"):
        assert cmd in help_result.stdout
