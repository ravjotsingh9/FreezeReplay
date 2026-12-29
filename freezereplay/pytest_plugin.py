"""pytest plugin for multi-task FreezeReplay snapshot suites."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from freezereplay.check import check
from freezereplay.report import MAX_FIELDS, changed_fields, format_miss

try:
    import pytest
except ImportError:  # pragma: no cover - pytest is an optional dependency
    pytest = None  # type: ignore[assignment]


def _fixture(func: Any) -> Any:
    if pytest is None:
        return func
    return pytest.fixture(func)


def frozen_cases(directory: Path | str) -> list[Path]:
    """Return sorted ``*.json`` frozen recordings inside ``directory``."""
    return sorted(path for path in Path(directory).glob("*.json") if path.is_file())


def pytest_addoption(parser: Any) -> None:
    """Register the ``--freezereplay-update`` option."""
    group = parser.getgroup("freezereplay", "FreezeReplay snapshot checks")
    group.addoption(
        "--freezereplay-update",
        action="store_true",
        default=False,
        help="Re-record agents live and update frozen recordings instead of failing on drift.",
    )


def _format_failure(frozen: Path | str, verdict: dict[str, Any]) -> str:
    first = verdict.get("first_drift") or {}
    kind = first.get("kind") or "fail"
    context = first.get("context") or ""
    if kind == "frozen_run_miss":
        lines = [f"FreezeReplay check failed for {frozen}: {context or kind}"]
        details = format_miss(first)
        if details:
            lines.append(details)
        return "\n".join(lines)
    header = f"FreezeReplay check failed for {frozen}: {kind} {context}".rstrip()
    lines = [header]
    fields = changed_fields({"": first.get("reference")}, {"": first.get("replay")})[:MAX_FIELDS]
    for item in fields:
        lines.append(format_miss({"fields": [{**item, "field": item["field"].lstrip(".") or "value"}]}))
    return "\n".join(lines)


@_fixture
def freezereplay_check(request: Any) -> Callable[..., dict[str, Any]]:
    """Fixture returning a callable that runs ``freezereplay.check`` and fails the test on drift."""

    def run_check(
        frozen: Path | str,
        *,
        agent: Callable[..., Any] | None = None,
        agent_config: Path | str | None = None,
        task_id: str | None = None,
        policy: Path | str | None = None,
        reference: Path | str | None = None,
        out: Path | str | None = None,
        replay_only: bool = False,
    ) -> dict[str, Any]:
        update = bool(request.config.getoption("--freezereplay-update"))
        verdict = check(
            frozen,
            agent=agent,
            agent_config=agent_config,
            task_id=task_id,
            policy=policy,
            reference=reference,
            out=out,
            replay_only=replay_only,
            update=update,
        )
        if verdict["verdict"] != "pass":
            pytest.fail(_format_failure(frozen, verdict), pytrace=False)
        return verdict

    return run_check
