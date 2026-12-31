"""What counts as a secret, and what may change on every run: the built-in rules, and those of a project."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

from freezereplay.policy import (
    CHANGING_VALUES,
    DEFAULT_POLICY_PATH,
    PATTERN_OPTIONS,
    RULE_OPTIONS,
    PolicyError,
    read_policy_file,
)
from freezereplay.redact.placeholders import PLACEHOLDER, json_value

SECRET_FIELD = "secret-field"
EMAIL = "email"

# A name ending in one of these holds a secret, such as ``db_password`` or ``OPENAI_API_KEY``.
SECRET_NAMES = (
    "password", "passwd", "pwd", "passphrase", "secret", "api key", "access token", "refresh token",
    "auth token", "session token", "id token", "private key", "secret key", "access key",
    "authorization", "cookie",
)  # fmt: skip
# Too common as the end of an ordinary name, such as ``next_token``.
WHOLE_NAMES = ("token",)

# Recorded text is often JSON inside JSON, where a line break is the two characters ``\n``.
START = r"(?:(?<![A-Za-z0-9_])|(?<=\\[nrt])|(?<=\\u[0-9a-fA-F]{4}))"
EMAIL_START = r"(?:(?<![A-Za-z0-9._%+\-\\])|(?<=\\[nrt])|(?<=\\u[0-9a-fA-F]{4}))"

# The value is the group ``v``, or the whole match.
CREDENTIALS = {
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    "url-password": r"[a-zA-Z][a-zA-Z0-9+.\-]{1,20}://[^\s/:@\"'<>]{0,200}:(?P<v>[^\s/@\"'<>]{1,200})@",
    "bearer-token": START + r"(?i:bearer|basic)\s+(?P<v>[A-Za-z0-9._~+/\-]{16,}=*)",
    "jwt": START + r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
    "aws-access-key": START + r"(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])",
    "github-token": START + r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})",
    "gitlab-token": START + r"glpat-[A-Za-z0-9_-]{20,}",
    "llm-api-key": START + r"sk-[A-Za-z0-9_-]{20,}",
    "stripe-key": START + r"(?:(?:sk|rk)_(?:live|test)|whsec)_[A-Za-z0-9]{16,}",
    "google-api-key": START + r"AIza[0-9A-Za-z_-]{35,}",
    "slack-token": START + r"(?:xox[abeoprs]-[A-Za-z0-9-]{10,}|xapp-[0-9]-[A-Z0-9]+-[0-9]+-[A-Za-z0-9]{10,})",
    "sendgrid-key": START + r"SG\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{40,}",
    "digitalocean-token": START + r"do[opr]_v1_[a-f0-9]{64}",
    "perplexity-key": START + r"pplx-[A-Za-z0-9]{48,}",
    "huggingface-token": START + r"hf_[A-Za-z0-9]{30,}",
    "package-token": START + r"(?:npm_[A-Za-z0-9]{36,}|pypi-[A-Za-z0-9_-]{40,})",
}
EMAIL_PATTERN = (
    EMAIL_START + r"[A-Za-z0-9._%+\-]{1,64}@(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,62})\.){1,8}[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9])"
)
BUILT_IN = (SECRET_FIELD, *CREDENTIALS, EMAIL)

# What ``changing_values`` knows by name. A match is a whole value, not a part of a longer number or word.
# Unlike in a secret, an underscore may stand next to it, as in ``report_2026-12-30.csv``.
_VALUE_START = START.replace("0-9_]", "0-9]")
CHANGING = {
    "date": _VALUE_START + r"(?<![0-9][-.])[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
    r"(?:(?=T[0-9]{2}:)|(?![A-Za-z0-9]|[-.][0-9]))",
    # The first line keeps out network addresses. Only a time with seconds can have an offset, as 09:00-12:00 is a range.
    "time": r"(?:" + _VALUE_START + r"|(?<=[0-9]T))(?<![0-9][:.])(?<![0-9A-Fa-f:]{2}:)"
    r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](?:\.[0-9]+)?(?:[+-][0-9]{2}:[0-9]{2})?)?Z?"
    r"(?![A-Za-z0-9]|[:.][0-9A-Za-z])",
    "uuid": _VALUE_START + r"[0-9A-Fa-f]{8}-(?:[0-9A-Fa-f]{4}-){3}[0-9A-Fa-f]{12}(?![A-Za-z0-9])",
}
# A string in JSON text. The group is there when it is the name of a field.
_JSON_STRING = re.compile(r"\"[^\"\\]*(?:\\.[^\"\\]*)*\"(\s*:)?")
# What stands for one character inside such a string. Two escapes can be one character, such as an emoji.
_JSON_CHARACTER = re.compile(
    r"\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\.|[^\\]", re.DOTALL
)


class RedactionError(ValueError):
    """The rules are not valid, or a file would still hold a value that must be redacted."""


class _Rule(NamedTuple):
    name: str
    pattern: re.Pattern[str]


class _Span(NamedTuple):
    start: int
    end: int
    rule: str
    value: str


class Rules:
    """The built-in rules, plus what a project adds or turns off in ``freezereplay.yaml``.

    ``changing`` holds the rules for values that a check ignores. They are not redacted.
    """

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        lists = {name: _texts(name, (options or {}).get(name)) for name in RULE_OPTIONS}
        self.off = lists["redact_off"]
        self.allowed = lists["redact_allow_credentials"]
        _known("redact_off", self.off, BUILT_IN)
        _known("redact_allow_credentials", self.allowed, CREDENTIALS)
        self._fields = {_plain(name) for name in lists["redact_fields"]}
        if "" in self._fields:
            raise RedactionError("redact_fields has a name with no letters or digits")

        self._project = [_project_rule("redact_patterns", item) for item in lists["redact_patterns"]]
        _no_name_twice("redact_patterns", [rule.name for rule in self._project], BUILT_IN)

        # An item without a pattern names a built-in rule. The order stays, because the first rule wins.
        items = lists[CHANGING_VALUES]
        named = [item for item in items if isinstance(item, str) and ":" not in item]
        _known(CHANGING_VALUES, named, CHANGING, ". To add a rule of your own, write `name: pattern`")
        self.changing = [
            _Rule(item, re.compile(CHANGING[item])) if item in named else _project_rule(CHANGING_VALUES, item)
            for item in items
        ]
        names = [rule.name for rule in self.changing]
        _no_name_twice(CHANGING_VALUES, names, CHANGING.keys() - set(named))

        self._patterns: list[_Rule] = []
        built_in_names = self._on(SECRET_FIELD)
        if built_in_names or self._fields:
            self._patterns += [
                _Rule(SECRET_FIELD, pattern) for pattern in _assignments(built_in_names, lists["redact_fields"])
            ]
        # The most specific context comes first, so a password that looks like an email stays whole.
        self._patterns += [_Rule(name, re.compile(text)) for name, text in CREDENTIALS.items() if self._on(name)]
        self._patterns += self._project
        if self._on(EMAIL):
            self._patterns.append(_Rule(EMAIL, re.compile(EMAIL_PATTERN)))
        # An agent sends the same messages with every model call. The key is the whole text, never the message
        # that holds it, so a message that changes is searched again.
        self._searched = lru_cache(maxsize=16384)(self._search)

    def _on(self, name: str) -> bool:
        return name not in self.off

    def is_secret_name(self, name: Any) -> bool:
        plain = _plain(str(name))
        if plain in self._fields:
            return True
        return self._on(SECRET_FIELD) and (plain in WHOLE_NAMES or plain.endswith(PLAIN_SECRET_NAMES))

    def number_rule(self, value: Any) -> str | None:
        """The project rule that covers a number, such as a customer number sent as an integer."""
        return next((rule.name for rule in self._project if rule.pattern.search(str(value))), None)

    def spans(self, text: str) -> list[_Span]:
        """Return ordered redaction match spans for ``text``, skipping any existing ``<redacted:...>`` placeholders."""
        # ``str(text)`` would be the name of an enum member, not its text.
        return list(self._searched(str.__str__(text)))

    def _search(self, text: str) -> tuple[_Span, ...]:
        taken = [match.span() for match in PLACEHOLDER.finditer(text)]
        found: list[_Span] = []
        while True:
            # A replaced value can uncover one that was glued to it, so look until nothing is new.
            before = len(found)
            for rule in self._patterns:
                for start, end in gaps_between(taken, len(text)):
                    found += _matches(rule, text, start, end)
                taken = sorted({*taken, *((span.start, span.end) for span in found)})
            if len(found) == before:
                return tuple(sorted(found))

    def changing_spans(self, text: str, redacted: list[_Span]) -> list[_Span]:
        """Return the ordered matches of the ``changing`` rules, outside of placeholders and ``redacted``, the ``spans`` of the text.

        Names of fields in JSON text do not count, because a check compares names exactly.
        """
        names, taken = bytearray(len(text)), bytearray(len(text))
        for start, end in _field_names(text):
            names[start:end] = b"\1" * (end - start)
        secrets = [match.span() for match in PLACEHOLDER.finditer(text)]
        secrets += [(span.start, span.end) for span in redacted]
        found: list[_Span] = []
        for start, end in gaps_between(sorted(secrets), len(text)):
            for rule in self.changing:
                for span in _matches(rule, text, start, end):
                    if 0 in names[span.start : span.end] and 1 not in taken[span.start : span.end]:
                        taken[span.start : span.end] = b"\1" * len(span.value)
                        found.append(span)
        return sorted(found)


def load_rules(path: Path | None = None, *, required: bool = False) -> Rules:
    """Read the project's rules from its policy file. Without a file, the built-in rules apply unless required."""
    source = Path(path or DEFAULT_POLICY_PATH)
    try:
        return Rules(read_policy_file(source, required=required))
    except PolicyError as exc:
        raise RedactionError(str(exc)) from exc
    except RedactionError as exc:
        raise RedactionError(f"{source}: {exc}") from exc


def _matches(rule: _Rule, text: str, start: int, end: int) -> Iterator[_Span]:
    """What a rule finds in one part of a text."""
    group = "v" if "v" in rule.pattern.groupindex else 0
    for match in rule.pattern.finditer(text[start:end]):
        if match.group(group):
            first, last = match.span(group)
            yield _Span(start + first, start + last, rule.name, match.group(group))


def _field_names(text: str) -> Iterator[tuple[int, int]]:
    """Where the names of fields are in JSON text, also in JSON text inside its strings."""
    if json_value(text) is None:
        return
    for match in _JSON_STRING.finditer(text):
        if match.group(1):
            yield match.span()
        elif '\\"' in match.group():  # Without an escaped quote there is no name inside.
            inner = list(_field_names(json.loads(match.group())))
            if inner:
                start = match.start() + 1
                places = [start + part.start() for part in _JSON_CHARACTER.finditer(match.group()[1:-1])]
                places.append(match.end() - 1)
                yield from ((places[first], places[last]) for first, last in inner)


def attribute_name(key: str) -> str:
    """The part of a span attribute's key that can name a secret."""
    return key.rpartition(".")[2]


def attribute_stays(key: str, value: Any, rules: Rules) -> bool:
    """Return whether a span attribute is exempt from redaction (task IDs, token usage, and non-secret numeric request settings)."""
    if key == "freezereplay.task.id" or key.startswith("gen_ai.usage."):
        return True
    # A number here is a setting such as ``max_tokens``, which a project's pattern could match by chance.
    setting = key.startswith("gen_ai.request.") and isinstance(value, (int, float))
    return setting and not rules.is_secret_name(attribute_name(key))


def gaps_between(taken: list[tuple[int, int]], length: int) -> list[tuple[int, int]]:
    """The parts of a text that the taken parts leave free."""
    gaps, position = [], 0
    for start, end in taken:
        if start > position:
            gaps.append((position, start))
        position = max(position, end)
    if position < length:
        gaps.append((position, length))
    return gaps


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


PLAIN_SECRET_NAMES = tuple(_plain(name) for name in SECRET_NAMES)


def _assignments(built_in: bool, extra: list[str]) -> list[re.Pattern[str]]:
    """Patterns for a secret name and its value inside text: JSON, headers, and ``name=value``."""

    def flexible(name: str) -> str:
        return r"[ _\-]?".join(re.escape(word) for word in re.split(r"[\s_\-]+", name) if word)

    names = [flexible(name) for name in SECRET_NAMES if name != "cookie"] if built_in else []
    names += [r"(?<![\w\-])" + flexible(name) for name in (*(WHOLE_NAMES if built_in else ()), *extra)]
    name = r"(?i:" + "|".join(names) + r")"
    patterns = [
        # "password": "value", where the value ends at the closing quote
        name + r"[\"']?\s*[:=]\s*\"(?P<v>(?:\\.|[^\"\\])+)\"",
        name + r"[\"']?\s*[:=]\s*'(?P<v>(?:\\.|[^'\\])+)'",
        # the same inside another JSON text, where each quote is escaped
        name + r"(?P<q>\\+[\"'])\s*:\s*(?P=q)(?P<v>(?:(?!(?P=q))[^\n])+)(?P=q)",
        # password=value
        name + r"\s*[:=]\s*(?:(?i:bearer|basic)\s+)?(?!(?i:bearer|basic)\b)(?P<v>[^\s\"'\\,;&<>{}\[\]()]{6,})",
    ]
    if built_in:
        patterns.insert(3, r"(?i:cookie)\s*:\s*(?P<v>[^\s\"'\\<>][^\r\n\"'\\<>]*)")
        patterns.insert(0, r"(?i:cookie)[\"']\s*:\s*\"(?P<v>(?:\\.|[^\"\\])+)\"")
    return [re.compile(pattern) for pattern in patterns]


def _project_rule(option: str, item: Any) -> _Rule:
    if isinstance(item, dict):
        # YAML reads `- name: pattern` as a mapping. It has already dropped the quotes.
        name, text = next(iter(item.items())) if len(item) == 1 else ("", "")
    else:
        name, _, text = item.partition(":")
        name, text = name.strip(), text.strip()
        if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
            text = text[1:-1]
    if not text or not isinstance(text, str) or not re.fullmatch(r"[a-z0-9-]+", name):
        raise RedactionError(
            f"write each {option} item as `name: pattern`, with a name like customer-number. "
            "Put a pattern that starts with [ or { in single quotes"
        )
    if "\b" in text:
        raise RedactionError(f"{option} {name} holds a backspace. Use single quotes, so that \\b stays as it is")
    try:
        pattern = re.compile(text)
    except re.error as exc:
        raise RedactionError(f"{option} {name} is not a valid pattern: {exc}") from exc
    if pattern.search(""):
        raise RedactionError(f"{option} {name} matches empty text")
    return _Rule(name, pattern)


def _texts(name: str, value: Any) -> list[Any]:
    if value is None:
        return []
    kinds = (str, int, dict) if name in PATTERN_OPTIONS else (str, int)
    if not isinstance(value, list) or not all(isinstance(item, kinds) and str(item).strip() for item in value):
        raise RedactionError(f"{name} must be a list of names, one `- item` per line")
    return [item if isinstance(item, dict) else str(item) for item in value]


def _no_name_twice(option: str, names: list[str], built_in: Collection[str] = ()) -> None:
    if len({*names, *built_in}) != len(names) + len(built_in):
        raise RedactionError(f"{option} uses a name twice, or the name of a built-in rule")


def _known(option: str, names: list[str], choices: Any, advice: str = "") -> None:
    unknown = [name for name in names if name not in choices]
    if unknown:
        raise RedactionError(f"{option} has no rule called {', '.join(unknown)}. Rules: {', '.join(choices)}{advice}")
