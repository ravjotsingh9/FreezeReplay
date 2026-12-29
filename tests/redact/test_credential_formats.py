"""Slack app, SendGrid, DigitalOcean, and Perplexity keys are replaced, and never written."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

from freezereplay.redact import CREDENTIALS, RedactionError, Redactor, Rules, write_checked

# Joined at run time, so that no scanner takes this file for a leak. None of them is real.
KEYS = {
    "slack": ("slack-token", "xapp" + "-1-A0123456789-1234567890123-" + "a1b2" * 16),
    "sendgrid": ("sendgrid-key", "SG" + "." + "a1B2_-" * 3 + "a1B2" + "." + "a1B2_-" * 7 + "a"),
    "digitalocean personal": ("digitalocean-token", "dop" + "_v1_" + "a1b2" * 16),
    "digitalocean oauth": ("digitalocean-token", "doo" + "_v1_" + "a1b2" * 16),
    "digitalocean refresh": ("digitalocean-token", "dor" + "_v1_" + "a1b2" * 16),
    "perplexity": ("perplexity-key", "pplx" + "-" + "a1B2" * 12),
}
each_key = pytest.mark.parametrize("rule, key", KEYS.values(), ids=KEYS)


@each_key
@pytest.mark.parametrize("wrap", ["{}", "key is {}.", "line\n{}\nline", "({})", "é{}é"])
def test_the_key_is_replaced(rule: str, key: str, wrap: str) -> None:
    text = wrap.format(key)
    expected = wrap.format(f"<redacted:{rule}:1>")
    for _ in range(3):
        assert Redactor(Rules()).text(text) == expected
        # The same inside one more layer of JSON text, where a line break is an escape.
        text, expected = json.dumps({"log": text}), json.dumps({"log": expected})


@each_key
@pytest.mark.parametrize("wrap", ["{}", "line\n{}"])
def test_the_last_search_refuses_the_key(tmp_path: Path, rule: str, key: str, wrap: str) -> None:
    for value in (wrap.format(key), json.dumps({"log": wrap.format(key)})):
        with pytest.raises(RedactionError, match=f"{rule} in log") as caught:
            write_checked(tmp_path / "run.json", {"log": value}, Rules({"redact_off": [rule]}))
        assert key not in str(caught.value)
        assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize(
    "text",
    [
        "xapp-1-setup and xapp-config-for-the-new-workspace-2026",
        "SG.Services.Notifications.EmailDeliveryConfiguration.DefaultSettings",
        "MSG." + "a1B2_-" * 3 + "a1B2." + "a1B2_-" * 7 + "a",
        "dop_v1_migration doo_v1_table dor_v1_" + "a1b2" * 4,
        "pplx-70b-online pplx-7b-chat-with-a-long-name-for-the-model-in-this-test",
    ],
)
def test_ordinary_words_stay(text: str) -> None:
    assert Redactor(Rules()).value(text) == text


def test_long_text_is_quick() -> None:
    # CPU time, so a busy machine does not count. This takes well under a second.
    patterns = [re.compile(CREDENTIALS[rule]) for rule in sorted({rule for rule, _ in KEYS.values()})]
    start = time.process_time()
    for part in ("xapp-1-", "xapp-1-A-1-", "SG.", "SG." + "a" * 22 + ".", "dop_v1_", "pplx-", "\\n"):
        for text in (part * (100_000 // len(part)), part + "1" * 100_000, part + "A" * 100_000):
            for pattern in patterns:
                list(pattern.finditer(text))
    assert time.process_time() - start < 5
