"""Compare two normalized span trees and report all drift."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from freezereplay.files import InputError
from freezereplay.freeze import load_run
from freezereplay.normalize import normalize_run
from freezereplay.path import parallel_runs
from freezereplay.redact.placeholders import canonical, placeholder_names, renamed_in

COMPARE_SCHEMA = "freezereplay.compare.v1"
# The tool arguments on a span, and any value inside them.
ARGUMENTS_PATH = re.compile(r"attributes\.gen_ai\.tool\.call\.arguments(?=[.\[]|$)")
# Takes a reference span and a replay span, and returns the second one without the differences to ignore.
Restore = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


def load_tree(path: Path) -> dict[str, Any]:
    """Read a run file as a tree that can be compared."""
    run = load_run(path)
    if (run.get("trace") or {}).get("roots") is None:
        # Two files without a trace would look the same.
        raise InputError(f"{path} has no trace")
    return normalize_run(run)


def compare_trees(reference: dict[str, Any], replay: dict[str, Any]) -> dict[str, Any]:
    """Compare two trees from ``normalize_run``."""
    drifts: list[dict[str, Any]] = []

    # Python says that 0 equals False. As JSON text they differ.
    if canonical(reference.get("final_answer")) != canonical(replay.get("final_answer")):
        drifts.append(
            _drift(
                kind="changed_answer",
                span_id="tree",
                context="final_answer",
                reference=reference.get("final_answer"),
                replay=replay.get("final_answer"),
            )
        )

    _compare_nodes(
        reference["trace"]["roots"],
        replay["trace"]["roots"],
        parent_id="tree",
        drifts=drifts,
    )
    return {
        "schema_version": COMPARE_SCHEMA,
        "match": not drifts,
        "first_drift": drifts[0] if drifts else None,
        "drifts": drifts,
    }


def _compare_nodes(
    reference: list[dict[str, Any]],
    replay: list[dict[str, Any]],
    parent_id: str,
    drifts: list[dict[str, Any]],
) -> None:
    replay = _pair_parallel(reference, replay)
    base_keys = [_child_key(node) for node in reference]
    cand_keys = [_child_key(node) for node in replay]

    if base_keys != cand_keys and sorted(base_keys) == sorted(cand_keys) and base_keys:
        drifts.append(
            _drift(
                kind="reordered_children",
                span_id=parent_id,
                context=f"span {parent_id} children",
                reference=base_keys,
                replay=cand_keys,
            )
        )
        _compare_by_key(reference, replay, drifts)
        return

    limit = min(len(reference), len(replay))
    for index in range(limit):
        base_child = reference[index]
        cand_child = replay[index]
        if _child_key(base_child) != _child_key(cand_child):
            drifts.append(
                _drift(
                    kind="renamed_span",
                    span_id=base_child.get("id") or f"{parent_id}.{index}",
                    context=_span_context(base_child),
                    reference=_child_key(base_child),
                    replay=_child_key(cand_child),
                )
            )
        _compare_span(base_child, cand_child, drifts)

    for extra in reference[limit:]:
        drifts.append(
            _drift(
                kind="missing_span",
                span_id=extra.get("id") or parent_id,
                context=_span_context(extra),
                reference=_child_key(extra),
                replay=None,
            )
        )
    for extra in replay[limit:]:
        drifts.append(
            _drift(
                kind="extra_span",
                span_id=extra.get("id") or parent_id,
                context=_span_context(extra),
                reference=None,
                replay=_child_key(extra),
            )
        )


def line_up_parallel(
    reference: list[dict[str, Any]], replay: list[dict[str, Any]], restore: Restore | None = None
) -> list[dict[str, Any]]:
    """Return the replay spans with every parallel group, at any depth, in the order of the reference.

    ``restore`` is used only to find the order.
    """
    paired = _pair_parallel(reference, replay, restore)
    return [
        *(
            {**new, "children": line_up_parallel(old.get("children") or [], new.get("children") or [], restore)}
            for old, new in zip(reference, paired, strict=False)
        ),
        *paired[len(reference) :],
    ]


def _pair_parallel(
    reference: list[dict[str, Any]],
    replay: list[dict[str, Any]],
    restore: Restore | None = None,
) -> list[dict[str, Any]]:
    """Put replay spans of a parallel group next to the reference span they match best.

    Only the reference knows its parallel groups. Spans outside a group keep their place.
    """
    paired: list[dict[str, Any]] = []
    for start, end in parallel_runs(reference):
        unused = replay[start:end]
        if end - start > 1:
            for base_child in reference[start:end]:
                if unused:
                    best = min(range(len(unused)), key=lambda i: _difference(base_child, unused[i], restore))
                    paired.append(unused.pop(best))
        paired.extend(unused)
    return [*paired, *replay[len(reference) :]]


def _difference(
    reference: dict[str, Any], replay: dict[str, Any], restore: Restore | None = None
) -> tuple[bool, int, int]:
    """How far apart two spans are.

    What ``restore`` ignores counts last, and so do the numbers of placeholders, as they may not be final yet.
    """
    exact = _count_drifts(reference, replay)
    if restore:
        replay = restore(reference, line_up_parallel([reference], [replay], restore)[0])
    names = {name: name.rsplit(":", 1)[0] for name in placeholder_names([reference, replay])}
    real = _count_drifts(renamed_in(reference, names), renamed_in(replay, names)) if names or restore else exact
    return _child_key(reference) != _child_key(replay), real, exact


def _count_drifts(reference: dict[str, Any], replay: dict[str, Any]) -> int:
    found: list[dict[str, Any]] = []
    _compare_span(reference, replay, found)
    return len(found)


def _compare_by_key(
    reference: list[dict[str, Any]],
    replay: list[dict[str, Any]],
    drifts: list[dict[str, Any]],
) -> None:
    unused = list(replay)
    for base_child in reference:
        match_index = next(i for i, cand in enumerate(unused) if _child_key(cand) == _child_key(base_child))
        _compare_span(base_child, unused.pop(match_index), drifts)


def _compare_span(
    reference: dict[str, Any],
    replay: dict[str, Any],
    drifts: list[dict[str, Any]],
) -> None:
    span_id = reference.get("id") or replay.get("id")
    if reference.get("name") != replay.get("name"):
        drifts.append(
            _drift(
                kind="renamed_span",
                span_id=span_id,
                context=_span_context(reference),
                reference=reference.get("name"),
                replay=replay.get("name"),
            )
        )
    _diff_values(
        reference.get("attributes") or {},
        replay.get("attributes") or {},
        span_id=span_id,
        steps=[],
        drifts=drifts,
        span_name=reference.get("name"),
    )
    _compare_nodes(
        reference.get("children") or [],
        replay.get("children") or [],
        parent_id=span_id or "tree",
        drifts=drifts,
    )


def _diff_values(
    reference: Any,
    replay: Any,
    span_id: str | None,
    steps: list[str],
    drifts: list[dict[str, Any]],
    span_name: str | None,
) -> None:
    if type(reference) is not type(replay):
        drifts.append(_changed(span_id, span_name, steps, reference, replay))
        return
    if isinstance(reference, dict):
        keys = sorted(set(reference) | set(replay))
        for key in keys:
            child_steps = [*steps, key]
            if key not in reference:
                drifts.append(_changed(span_id, span_name, child_steps, None, replay[key]))
            elif key not in replay:
                drifts.append(_changed(span_id, span_name, child_steps, reference[key], None))
            else:
                _diff_values(
                    reference[key],
                    replay[key],
                    span_id,
                    child_steps,
                    drifts,
                    span_name,
                )
        return
    if isinstance(reference, list):
        if len(reference) != len(replay):
            drifts.append(_changed(span_id, span_name, steps, reference, replay))
            return
        for index, (base_item, cand_item) in enumerate(zip(reference, replay, strict=True)):
            _diff_values(
                base_item,
                cand_item,
                span_id,
                [*steps, f"[{index}]"],
                drifts,
                span_name,
            )
        return
    if reference != replay:
        drifts.append(_changed(span_id, span_name, steps, reference, replay))


def _changed(
    span_id: str | None,
    span_name: str | None,
    steps: list[str],
    reference: Any,
    replay: Any,
) -> dict[str, Any]:
    path = "attributes" + "".join(step if step.startswith("[") else f".{step}" for step in steps)
    kind = "changed_arguments" if ARGUMENTS_PATH.match(path) else "changed_field"
    drift = _drift(
        kind=kind,
        span_id=span_id,
        context=f"span {span_id} {span_name} {path}",
        reference=reference,
        replay=replay,
    )
    return {**drift, "field_path": steps}


def _child_key(node: dict[str, Any]) -> str:
    attrs = node.get("attributes") or {}
    tool = attrs.get("gen_ai.tool.name")
    operation = attrs.get("gen_ai.operation.name")
    return "|".join("" if part is None else str(part) for part in (node.get("name"), operation, tool))


def _span_context(node: dict[str, Any]) -> str:
    return f"span {node.get('id')} {node.get('name')}"


def _drift(
    kind: str,
    span_id: str | None,
    context: str,
    reference: Any,
    replay: Any,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "span_id": span_id,
        "context": context,
        "reference": reference,
        "replay": replay,
    }
