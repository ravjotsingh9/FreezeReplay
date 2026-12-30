"""Classify drift from the comparison and report token/cost deltas as a CI verdict."""

from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from freezereplay.files import StrictYaml, read_yaml

if TYPE_CHECKING:
    from freezereplay.redact.rules import Rules


POLICY_SCHEMA = "freezereplay.policy.v1"
VERDICT_SCHEMA = "freezereplay.verdict.v1"
DEFAULT_POLICY_PATH = Path("freezereplay.yaml")

DEFAULT_POLICY: dict[str, Any] = {
    "schema_version": POLICY_SCHEMA,
    "allowed_changed_fields": [],
    "max_token_increase": None,
    "max_cost_increase": None,
    "cost_per_1k_input_tokens": 0.0,
    "cost_per_1k_output_tokens": 0.0,
}
# Read by ``freezereplay.redact``. They are named here so that a misspelled key can be rejected.
REDACT_OPTIONS = ("redact_fields", "redact_patterns", "redact_off", "redact_allow_credentials")
CHANGING_VALUES = "changing_values"
RULE_OPTIONS = (*REDACT_OPTIONS, CHANGING_VALUES)
# The lists in which an item can be a name and its pattern.
PATTERN_OPTIONS = ("redact_patterns", CHANGING_VALUES)
LISTS = ("allowed_changed_fields",)
NUMBERS = {
    "max_token_increase": int,
    "max_cost_increase": float,
    "cost_per_1k_input_tokens": float,
    "cost_per_1k_output_tokens": float,
}


class PolicyError(ValueError):
    """The policy file cannot be read, or a value in it cannot be used."""


class PolicyLoader(StrictYaml, yaml.SafeLoader):
    """Reads keys and rules as text, so that a pattern such as ``0x1F`` or ``1_000`` stays as written."""

    def compose_node(self, parent: Any, index: Any) -> yaml.Node:
        event = self.peek_event()
        if event.anchor or getattr(event, "tag", None):
            # In ``code: &a b`` and ``code: !a b`` the value is only ``b``, which changes a pattern without a word.
            problem = "a value that starts with &, *, or ! needs quotes"
            raise yaml.composer.ComposerError(None, None, problem, event.start_mark)
        node = super().compose_node(parent, index)
        is_key = index is None and parent is not None
        is_rules = getattr(index, "value", None) in RULE_OPTIONS and not isinstance(node, yaml.ScalarNode)
        if is_key or is_rules:
            _keep_text(node)
        return node


def _keep_text(node: yaml.Node) -> None:
    if isinstance(node, yaml.ScalarNode):
        node.tag = "tag:yaml.org,2002:str"
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            _keep_text(item)
    else:
        for _, value in node.value:
            _keep_text(value)


def load_policy(path: Path | None = None, *, required: bool = False) -> dict[str, Any]:
    """Read a policy file over the defaults. Without a file, the defaults apply unless required."""
    policy = deepcopy(DEFAULT_POLICY)
    if path is None:
        return policy
    payload = read_policy_file(Path(path), required=required)
    if payload is None:
        print(f"freezereplay: no policy file at {path}, using the default policy", file=sys.stderr)
        return policy
    _check_values(Path(path), payload)
    policy.update(payload)
    return policy


def load_policy_and_rules(path: Path | None = None, *, required: bool = False) -> tuple[dict[str, Any], Rules]:
    """Read a policy file once and return both validated policy settings and the rules for values."""
    from freezereplay.redact.rules import RedactionError, Rules

    policy = deepcopy(DEFAULT_POLICY)
    if path is None:
        return policy, Rules()
    source = Path(path)
    payload = read_policy_file(source, required=required)
    if payload is None:
        print(f"freezereplay: no policy file at {path}, using the default policy", file=sys.stderr)
        return policy, Rules()
    try:
        rules = Rules(payload)
    except RedactionError as exc:
        raise RedactionError(f"{source}: {exc}") from exc
    _check_values(source, payload)
    policy.update(payload)
    return policy, rules


def _check_values(path: Path, payload: dict[str, Any]) -> None:
    """Reject values of the wrong type, before anything is replayed."""
    for key in LISTS:
        if not isinstance(payload.get(key), (list, str, type(None))):
            raise PolicyError(f"policy file {path}: {key} must be a list")
        if key in payload and not isinstance(payload[key], list):
            payload[key] = [payload[key]] if payload[key] else []
    for item in payload.get("allowed_changed_fields") or []:
        if not isinstance(item, str):
            raise PolicyError(
                f"policy file {path}: allowed_changed_fields must hold field names. Quote a name such as 'no' or '5'"
            )
    for key, convert in NUMBERS.items():
        if payload.get(key) == []:
            payload[key] = None
        if payload.get(key) is None:
            continue
        try:
            # ``yes`` would count as 1, and no cost is more than ``nan`` or infinity.
            if isinstance(payload[key], bool) or not math.isfinite(convert(payload[key])):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise PolicyError(f"policy file {path}: {key} must be a number") from exc


def apply_policy(
    compare_report: dict[str, Any],
    reference: dict[str, Any],
    replay: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a tree comparison report against policy rules and token/cost budgets to produce a CI verdict without re-diffing the span trees."""
    rules = policy or DEFAULT_POLICY
    allowed: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for item in compare_report.get("drifts") or []:
        if _is_allowed(item, rules):
            allowed.append(item)
            continue
        failures.append(item)

    token_delta = _token_delta(reference, replay)
    cost_delta = _cost_delta(token_delta, reference, replay, rules)
    budget_failures = _budget_failures(token_delta, cost_delta, rules)
    failures.extend(budget_failures)

    first = failures[0] if failures else None
    return {
        "schema_version": VERDICT_SCHEMA,
        "verdict": "fail" if failures else "pass",
        "first_drift": first,
        "allowed": allowed,
        "failures": failures,
        "token_delta": token_delta,
        "cost_delta": cost_delta,
        "compare": {
            "schema_version": compare_report.get("schema_version"),
            "match": compare_report.get("match"),
            "first_drift": compare_report.get("first_drift"),
            "drifts": compare_report.get("drifts") or [],
        },
    }


def _is_allowed(item: dict[str, Any], rules: dict[str, Any]) -> bool:
    if item.get("kind") != "changed_field":
        return False
    return any(_covers(name, item) for name in rules.get("allowed_changed_fields") or [])


def _covers(name: str, item: dict[str, Any]) -> bool:
    """Whether an allowed name is the changed value, or an attribute or value that holds it."""
    if name.startswith("attributes."):
        name = name[len("attributes.") :]
    # Go one step at a time: a dot can also be part of a key.
    field = ""
    for step in item.get("field_path") or []:
        field += step if step.startswith("[") or not field else f".{step}"
        if field == name:
            return True
    return False


def _token_delta(reference: dict[str, Any], replay: dict[str, Any]) -> dict[str, int]:
    base = reference["token_totals"]
    cand = replay["token_totals"]
    return {
        "reference_input_tokens": base["input_tokens"],
        "replay_input_tokens": cand["input_tokens"],
        "input_tokens": cand["input_tokens"] - base["input_tokens"],
        "reference_output_tokens": base["output_tokens"],
        "replay_output_tokens": cand["output_tokens"],
        "output_tokens": cand["output_tokens"] - base["output_tokens"],
        "reference_total_tokens": base["total_tokens"],
        "replay_total_tokens": cand["total_tokens"],
        "total_tokens": cand["total_tokens"] - base["total_tokens"],
    }


def _cost_delta(
    token_delta: dict[str, int],
    reference: dict[str, Any],
    replay: dict[str, Any],
    rules: dict[str, Any],
) -> dict[str, Any]:
    base_cost = _tree_cost(reference, rules)
    cand_cost = _tree_cost(replay, rules)
    return {
        "reference": base_cost,
        "replay": cand_cost,
        "delta": round(cand_cost - base_cost, 6),
        "input_tokens": token_delta["input_tokens"],
        "output_tokens": token_delta["output_tokens"],
    }


def _tree_cost(tree: dict[str, Any], rules: dict[str, Any]) -> float:
    totals = tree["token_totals"]
    input_rate = float(rules.get("cost_per_1k_input_tokens") or 0.0)
    output_rate = float(rules.get("cost_per_1k_output_tokens") or 0.0)
    return (totals["input_tokens"] / 1000.0) * input_rate + (totals["output_tokens"] / 1000.0) * output_rate


def _budget_failures(
    token_delta: dict[str, int],
    cost_delta: dict[str, Any],
    rules: dict[str, Any],
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    max_tokens = rules.get("max_token_increase")
    if max_tokens is not None and token_delta["total_tokens"] > int(max_tokens):
        failures.append(
            {
                "kind": "token_budget",
                "span_id": "tree",
                "context": "token_totals.total_tokens",
                "reference": token_delta["reference_total_tokens"],
                "replay": token_delta["replay_total_tokens"],
            }
        )
    max_cost = rules.get("max_cost_increase")
    if max_cost is not None and cost_delta["delta"] > float(max_cost):
        failures.append(
            {
                "kind": "cost_budget",
                "span_id": "tree",
                "context": "cost_totals.total_cost",
                "reference": cost_delta["reference"],
                "replay": cost_delta["replay"],
            }
        )
    return failures


def _is_flat(key: str, value: Any) -> bool:
    """Whether a value holds no other keys. A rule under the wrong key would be ignored."""
    items = value if isinstance(value, list) else [value]
    if key in PATTERN_OPTIONS and isinstance(value, list):
        # An item can be one name and its pattern.
        items = [item for item in items if not _is_named_text(item)]
    return not any(isinstance(item, (list, dict)) for item in items)


def _is_named_text(item: Any) -> bool:
    return isinstance(item, dict) and len(item) == 1 and all(isinstance(text, str) for text in item.values())


def read_policy_file(path: Path, *, required: bool = False) -> dict[str, Any] | None:
    """Parse and validate a YAML or JSON policy file, or return ``None`` if it is missing and ``required=False``."""
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            payload = json.loads(text)
        else:
            payload = read_yaml(text, PolicyLoader)
            payload = {} if payload is None else payload  # Nothing in it but comments.
    except (FileNotFoundError, NotADirectoryError):
        if required:
            raise PolicyError(f"policy file not found: {path}") from None
        return None
    except OSError as exc:
        raise PolicyError(f"cannot read policy file {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise PolicyError(f"cannot read policy file {path}: {exc}") from exc
    except RecursionError:
        raise PolicyError(f"cannot read policy file {path}: it is nested too deeply") from None
    if not isinstance(payload, dict):
        raise PolicyError(f"policy file {path} must be a mapping")
    for key, value in payload.items():
        if not _is_flat(key, value):
            raise PolicyError(
                f"policy file {path}: {key} must be one value, or a flat list of single values. "
                "Check the indentation, and quote text that starts with [ or {"
            )
    schema = payload.get("schema_version", POLICY_SCHEMA)
    if schema != POLICY_SCHEMA:
        raise PolicyError(
            f"policy file {path}: schema_version must be {POLICY_SCHEMA}, or left out to use it, got {schema!r}"
        )
    known = (*DEFAULT_POLICY, *RULE_OPTIONS)
    unknown = [key for key in payload if key not in known]
    if unknown:
        raise PolicyError(f"policy file {path}: unknown key {', '.join(unknown)}. Known keys: {', '.join(known)}")
    return payload
