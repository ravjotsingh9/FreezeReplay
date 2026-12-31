"""Search a finished file for what must not be in it, before it is written."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

from freezereplay.redact.placeholders import PLACEHOLDER, json_value
from freezereplay.redact.replace import Replacer
from freezereplay.redact.rules import (
    CREDENTIALS,
    EMAIL,
    SECRET_FIELD,
    RedactionError,
    Rules,
    attribute_name,
    attribute_stays,
    gaps_between,
)


def write_checked(
    path: Path,
    payload: dict[str, Any],
    rules: Rules,
    layout: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> Path:
    """Write a redacted file, after a last search for what must not be in it.

    ``layout`` rearranges the payload for the file. The search comes first, because it depends on where a value is
    and on the names around it.
    """
    refuse_credentials(payload, rules)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layout(payload) if layout else payload, indent=2) + "\n", encoding="utf-8")
    if rules.off:
        print(f"freezereplay: redaction rules turned off: {', '.join(rules.off)}", file=sys.stderr)
    return path


def refuse_credentials(payload: Any, rules: Rules) -> None:
    """Raise when a finished file still holds a credential, a secret field, or an email address.

    The error never shows the value. Credential formats are checked even when their rule is turned
    off, unless the project explicitly allows them. ``secret-field`` and ``email`` are checked as the
    project set them up, and not in the values that redaction keeps on purpose.
    """
    patterns = {name: re.compile(text) for name, text in CREDENTIALS.items() if name not in rules.allowed}
    built_in, project = Replacer(Rules()), Replacer(rules)

    @cache
    def credentials(text: str) -> list[str]:
        gaps = gaps_between([match.span() for match in PLACEHOLDER.finditer(text)], len(text))
        return [
            name for name, pattern in patterns.items() if any(pattern.search(text[start:end]) for start, end in gaps)
        ]

    def search(
        value: Any, path: str, where: tuple[Any, ...], secret: bool = False, kept: bool = False
    ) -> Iterator[str]:
        place = path.strip() or "the file"
        kept = kept or _stays(where, value, rules)
        if isinstance(value, dict):
            for key, item in value.items():
                in_name = list(search(str(key), f"{path} (a field name)", (*where, None), kept=kept))
                yield from in_name
                inside = (*where, key)
                if secret:
                    # A name below a secret field can be part of the secret, so the path ends above it.
                    yield from search(item, path, inside, secret, kept)
                    continue
                safe = "(a hidden name)" if in_name else project.text(built_in.text(str(key)))
                part = _node_part(inside)
                name = attribute_name(str(key)) if len(part) == 2 and part[0] == "attributes" else key
                yield from search(item, f"{path}.{safe}" if path else safe, inside, rules.is_secret_name(name), kept)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                yield from search(item, path if secret else f"{path}[{index}]", (*where, index), secret, kept)
        elif secret and not kept and _is_raw_secret(value):
            yield f"{SECRET_FIELD} in {place}"
        if isinstance(value, str):
            for name in credentials(str.__str__(value)):  # ``str(value)`` would be the name of an enum member.
                yield f"{name} in {place}"
            decoded = json_value(value)
            if not kept:
                # Redaction decodes an attribute first, and then `page.token` is not a secret name. Do the same.
                part = _node_part(where)
                by_name = not isinstance(decoded, (dict, list)) or len(part) != 2 or part[0] != "attributes"
                for span in rules.spans(value):
                    if span.rule == EMAIL or (span.rule == SECRET_FIELD and by_name):
                        yield f"{span.rule} in {place}"
            if decoded is not None:
                yield from search(decoded, path, (*where, None), secret, kept)

    found = list(dict.fromkeys(search(payload, "", ())))
    if found:
        more = f", and {len(found) - 5} more" if len(found) > 5 else ""
        rules_found = {item.partition(" in ")[0] for item in found}
        advice = []
        if rules_found & set(CREDENTIALS):
            advice.append("For a credential, turn its rule on again, or list it in redact_allow_credentials.")
        if rules_found & {SECRET_FIELD, EMAIL}:
            advice.append(
                "For secret-field or email, add a redact_patterns rule for the value, or list the rule in redact_off."
            )
        raise RedactionError(
            f"nothing was written, because a value that must be redacted is still there: {'; '.join(found[:5])}{more}. "
            + " ".join(advice)
        )


def _node_part(where: tuple[Any, ...]) -> tuple[Any, ...]:
    """The rest of a position in a file, counted from the span that holds it. Empty outside spans."""
    if where[:2] != ("trace", "roots"):
        return ()
    rest = where[3:]
    while rest[:1] == ("children",):
        rest = rest[2:]
    return rest


def _stays(where: tuple[Any, ...], value: Any, rules: Rules) -> bool:
    """Whether redaction keeps the value at this position in a file on purpose."""
    if where in (("task", "id"), ("task_id",)) or (where[:1] == ("llm_calls",) and where[2:] == ("usage",)):
        return True
    part = _node_part(where)
    if len(part) != 2:
        return False
    # An encoding is listed under the name of its attribute, which can be a secret name.
    return part[0] == "attribute_encodings" or (part[0] == "attributes" and attribute_stays(str(part[1]), value, rules))


def _is_raw_secret(value: Any) -> bool:
    """Whether the value of a secret field is more than a placeholder, such as ``Bearer <redacted:...>``."""
    if value is None or isinstance(value, bool):
        return False
    text = str(value).strip()
    rest = PLACEHOLDER.sub("", text).strip()
    return bool(rest) and (rest == text or rest.lower() not in ("bearer", "basic"))
