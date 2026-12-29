"""Match what an agent does during replay with a redacted recording."""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from typing import Any

from freezereplay.redact.placeholders import (
    PLACEHOLDER,
    canonical,
    json_value,
    placeholder_names,
    placeholder_pairs,
    renamed_in,
)
from freezereplay.redact.replace import Replacer


class Redactor(Replacer):
    """Redacts, and links the real values of a replay to the placeholders of its recording."""

    def fork(self) -> Redactor:
        """A copy whose new links can be dropped, or kept with ``adopt``."""
        other = copy(self)
        other._placeholders, other._values = dict(self._placeholders), dict(self._values)
        other._last, other._issued = dict(self._last), set(self._issued)
        return other

    def adopt(self, other: Redactor) -> None:
        self._placeholders, self._values = other._placeholders, other._values
        self._last, self._issued = other._last, other._issued

    # Requests

    def matches(self, recorded: Any, new: Any, secret: bool = False) -> bool:
        """Return whether ``new`` matches ``recorded``, binding plaintext secrets or PII in ``new`` to the corresponding placeholders in ``recorded``.

        Mutates placeholder bindings as it traverses, so invoke on a ``fork()`` and call ``adopt()`` only if the full match succeeds.
        """
        if isinstance(recorded, dict) and isinstance(new, dict):
            if len(recorded) != len(new):
                return False
            return all(
                partner is not None
                and self.matches(recorded[key], new[partner], secret or self.rules.is_secret_name(partner))
                for key, partner in self._partners(recorded, new)
            )
        if isinstance(recorded, (list, tuple)) and isinstance(new, (list, tuple)):
            return len(recorded) == len(new) and all(
                self.matches(before, after, secret) for before, after in zip(recorded, new, strict=True)
            )
        if not isinstance(recorded, str):
            return canonical(recorded) == canonical(new)
        placeholder = PLACEHOLDER.fullmatch(recorded)
        whole = self._whole(new, secret)
        if placeholder and whole and whole[0] == placeholder.group(1):
            return self._link(*whole, recorded)
        return isinstance(new, str) and self._string_matches(recorded, new)

    def _string_matches(self, recorded: str, new: str) -> bool:
        return self._text_matches(recorded, new) or self._json_text_matches(recorded, new)

    def _json_text_matches(self, recorded: str, new: str) -> bool:
        """Whether JSON text becomes the recorded text once it is redacted, apart from the numbers."""
        if not PLACEHOLDER.search(recorded) or json_value(new) is None:
            return False
        redacted, values = self._redacted_alone(recorded, new)
        if PLACEHOLDER.sub("\0", redacted) != PLACEHOLDER.sub("\0", recorded):
            return False
        for before, after in zip(PLACEHOLDER.finditer(recorded), PLACEHOLDER.finditer(redacted), strict=False):
            if after.group() not in values:
                if before.group() != after.group():
                    return False
                continue
            rule, value = values[after.group()]
            if before.group(1) != after.group(1) or not self._link(rule, value, before.group()):
                return False
        return True

    def _redacted_alone(self, recorded: str, new: str) -> tuple[str, dict[str, tuple[str, str]]]:
        """``new`` redacted with numbers of its own, and the rule and value behind each new placeholder."""
        alone = Redactor(self.rules)
        alone.reserve([recorded, new])
        return alone.value(new), alone._values

    def _partners(self, recorded: dict[Any, Any], new: dict[Any, Any]) -> Iterator[tuple[Any, Any]]:
        """Pair each recorded key with the new one. A key can hold a redacted value too."""
        spare = [key for key in new if key not in recorded]
        for key in recorded:
            if key in new:
                yield key, key
                continue
            partner = next(
                (other for other in spare if isinstance(key, str) and isinstance(other, str)
                 and self._string_matches(key, other)), None
            )  # fmt: skip
            if partner is not None:
                spare.remove(partner)
            yield key, partner

    def _text_matches(self, recorded: str, new: str) -> bool:
        if recorded == new:
            return True
        placeholders = list(PLACEHOLDER.finditer(recorded))
        if not placeholders:
            return False
        spans = {span.start: span for span in self.rules.spans(new)}
        at = position = 0
        links = []
        for placeholder in placeholders:
            literal = recorded[position : placeholder.start()]
            if not new.startswith(literal, at):
                return False
            at, position = at + len(literal), placeholder.end()
            if new.startswith(placeholder.group(), at):
                at += len(placeholder.group())
                continue
            span = spans.get(at)
            if span is None or span.rule != placeholder.group(1):
                return False
            links.append((span.rule, span.value, placeholder.group()))
            at = span.end
        attempt = self.fork()
        if new[at:] != recorded[position:] or not all(attempt._link(*link) for link in links):
            return False
        self.adopt(attempt)
        return True

    def shown(self, recorded: Any, new: Any) -> tuple[Any, Any]:
        """Format a failed match for diff display by redacting both ``recorded`` and ``new`` while aligning matching placeholders so only real differences appear."""
        other = self.fork()
        lined_up = other._line_up(recorded, new, False)
        return other.value(recorded), other.value(lined_up)

    def _line_up(self, recorded: Any, new: Any, secret: bool) -> Any:
        attempt = self.fork()
        if attempt.matches(recorded, new, secret):
            self.adopt(attempt)
            return recorded
        if isinstance(recorded, dict) and isinstance(new, dict):
            return {
                key: self._line_up(recorded[key], item, secret or self.rules.is_secret_name(key))
                if key in recorded
                else item
                for key, item in new.items()
            }
        if isinstance(recorded, (list, tuple)) and isinstance(new, (list, tuple)):
            return [
                *(self._line_up(before, after, secret) for before, after in zip(recorded, new, strict=False)),
                *new[len(recorded) :],
            ]
        if isinstance(recorded, str) and isinstance(new, str) and not secret:
            # Only for display: assume that values of one rule kept their order.
            expected = list(PLACEHOLDER.finditer(recorded))
            redacted, values = self._redacted_alone(recorded, new)
            for match in PLACEHOLDER.finditer(redacted):
                partner = next((item for item in expected if item.group(1) == match.group(1)), None)
                if partner and match.group() in values:
                    expected.remove(partner)
                    self._link(*values[match.group()], partner.group())
        return new

    # The finished replay

    def settle(self, recorded: Any, new: Any, known: frozenset[str] = frozenset()) -> Any:
        """Align placeholder numbers in ``new`` for redacted values observed only outside matched requests (for example, in ``final_answer``).

        ``new`` must already be redacted. Placeholders present in ``recorded`` are already fixed, and placeholders in ``known`` represent resolved values whose mismatch indicates real drift.
        """
        old_names, new_names = placeholder_names(recorded), placeholder_names(new)
        renamed: dict[str, str] = {}
        for old, fresh in placeholder_pairs(recorded, new):
            free = fresh.group() not in old_names and old.group() not in {*new_names, *known}
            if free and old.group(1) == fresh.group(1) and old.group() not in renamed.values():
                renamed.setdefault(fresh.group(), old.group())
        return renamed_in(new, renamed)
