"""Replace the values that the rules find with numbered placeholders."""

from __future__ import annotations

import json
from typing import Any

from freezereplay.redact.placeholders import PLACEHOLDER, json_value, placeholder_names, strings
from freezereplay.redact.rules import SECRET_FIELD, Rules, attribute_name, attribute_stays, load_rules


class Replacer:
    """Replaces values with placeholders, and remembers which value got which."""

    def __init__(self, rules: Rules | None = None) -> None:
        self.rules = rules or load_rules()
        self._placeholders: dict[tuple[str, str], str] = {}
        self._values: dict[str, tuple[str, str]] = {}
        self._last: dict[str, int] = {}
        self._issued: set[str] = set()

    def reserve(self, payload: Any) -> None:
        """Never give a new value a number that is already used in this payload."""
        for text in strings(payload):
            for match in PLACEHOLDER.finditer(text):
                rule, number = match.group(1), int(match.group(2))
                self._last[rule] = max(self._last.get(rule, 0), number)

    def value(self, value: Any, secret: bool = False) -> Any:
        """Return a redacted copy. ``secret`` means that the name of the value marks it as one."""
        if isinstance(value, dict):
            return {
                self.value(key) if isinstance(key, str) else key: self.value(
                    item, secret or self.rules.is_secret_name(key)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.value(item, secret) for item in value]
        whole = self._whole(value, secret)
        if whole:
            return self._placeholder(*whole)
        if not isinstance(value, str):
            return value
        text = self.text(value)
        decoded = json_value(text)
        if decoded is None:
            raw = json_value(value)
            # A placeholder can break the JSON text around an escaped quote. Then start from what it holds.
            return text if raw is None else self.value(json.dumps(self.value(raw)))
        # The patterns for text miss a number, a list, or an object below a secret name.
        own = {name: self._values[name][1] for name in placeholder_names(text) - placeholder_names(value)}
        rest = self._rest(decoded, False, own)
        # Writing it again can bring out something new, so repeat until nothing changes.
        return text if rest == decoded else self.value(json.dumps(rest))

    def _rest(self, value: Any, secret: bool, own: dict[str, str]) -> Any:
        """Redact what the patterns for text left in decoded JSON text.

        ``own`` holds the values that they did replace. A secret that is only partly replaced gets its raw
        value back first, because a number in it would say nothing about the value.
        """
        if isinstance(value, dict):
            return {
                self.value(key): self._rest(item, secret or self.rules.is_secret_name(key), own)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self._rest(item, secret, own) for item in value]
        if not isinstance(value, str):
            return self.value(value, secret)
        if secret:
            if PLACEHOLDER.fullmatch(value):
                return value
            return self.value(PLACEHOLDER.sub(lambda match: own.get(match.group(), match.group()), value), True)
        decoded = json_value(value)
        if decoded is None:
            return self.text(value)
        rest = self._rest(decoded, False, own)
        return value if rest == decoded else json.dumps(rest)

    def text(self, text: str) -> str:
        pieces, position = [], 0
        for span in self.rules.spans(text):
            pieces += [text[position : span.start], self._placeholder(span.rule, span.value)]
            position = span.end
        return "".join([*pieces, text[position:]]) if pieces else str(text)

    def _whole(self, value: Any, secret: bool) -> tuple[str, str] | None:
        """The rule for a value that is replaced as a whole."""
        if value is None or isinstance(value, bool) or value == "":
            return None
        if isinstance(value, str):
            return (SECRET_FIELD, str(value)) if secret and not PLACEHOLDER.fullmatch(value) else None
        if not isinstance(value, (int, float)):
            return None
        rule = SECRET_FIELD if secret else self.rules.number_rule(value)
        return (rule, str(value)) if rule else None

    def _placeholder(self, rule: str, value: str) -> str:
        known = self._placeholders.get((rule, value))
        if known:
            return known
        self._last[rule] = self._last.get(rule, 0) + 1
        placeholder = f"<redacted:{rule}:{self._last[rule]}>"
        self._issued.add(placeholder)
        self._link(rule, value, placeholder)
        return placeholder

    def _link(self, rule: str, value: str, placeholder: str) -> bool:
        """Tie a value to a placeholder, unless either is already tied to something else."""
        known = self._placeholders.get((rule, value))
        if known == placeholder:
            return True
        if placeholder in self._values or known:
            return False
        self._placeholders[(rule, value)] = placeholder
        self._values[placeholder] = (rule, value)
        return True

    # Whole files

    def redact_run(self, run: dict[str, Any]) -> dict[str, Any]:
        """Redact a run. Ids, times, and token counts stay as they are."""
        self.reserve(run)
        trace = run.get("trace") or {}
        return {
            **run,
            "task": self._task(run.get("task")),
            "final_answer": self.value(run.get("final_answer")),
            "trace": {**trace, "roots": [self._node(root) for root in trace.get("roots") or []]},
        }

    def redact_frozen(self, frozen: dict[str, Any]) -> dict[str, Any]:
        """Redact a frozen run. The order fixes the numbers."""
        self.reserve(frozen)
        redacted = {
            **frozen,
            "task": self._task(frozen.get("task")),
            "llm_calls": [self._call(call, "usage") for call in frozen.get("llm_calls") or []],
            "tool_calls": [self._call(call) for call in frozen.get("tool_calls") or []],
            "final_answer": self.value(frozen.get("final_answer")),
        }
        if "trace" in frozen:
            roots = (frozen["trace"] or {}).get("roots") or []
            redacted["trace"] = {**(frozen["trace"] or {}), "roots": [self._node(root) for root in roots]}
        return redacted

    def _task(self, task: Any) -> Any:
        if not isinstance(task, dict) or "id" not in task:
            return self.value(task)
        # The id names the file and picks the agent, so it has to stay.
        redacted = self.value({key: item for key, item in task.items() if key != "id"})
        return {"id": task["id"], **redacted}

    def _call(self, call: dict[str, Any], *keep: str) -> dict[str, Any]:
        return {key: item if key in ("index", *keep) else self.value(item) for key, item in call.items()}

    def _node(self, node: dict[str, Any]) -> dict[str, Any]:
        redacted = dict(node)
        if isinstance(node.get("name"), str):
            redacted["name"] = self.text(node["name"])
        redacted["attributes"] = {key: self._attribute(node, key) for key in node.get("attributes") or {}}
        if "error" in node:
            redacted["error"] = self.value(node["error"])
        if "children" in node:
            redacted["children"] = [self._node(child) for child in node["children"] or []]
        return redacted

    def _attribute(self, node: dict[str, Any], key: str) -> Any:
        value = node["attributes"][key]
        if attribute_stays(key, value, self.rules):
            return value
        secret = self.rules.is_secret_name(attribute_name(key))
        if not isinstance(value, str) or secret:
            return self.value(value, secret)
        if (node.get("attribute_encodings") or {}).get(key) == "text":
            return self.value(value)
        decoded = json_value(value)
        if not isinstance(decoded, (dict, list)):
            return self.value(value)
        redacted = self.value(decoded)
        return value if redacted == decoded else json.dumps(redacted)
