"""Tests for secret redaction helpers."""

import json
import time

import pytest

from core.redaction import REPLACEMENT, contains_secret, load_secret_values, scrub


def test_load_secret_values_filters_short_blanks_and_orders_longest_first(tmp_path):
    values_file = tmp_path / "secret-values"
    values_file.write_text(
        "\n".join(
            [
                "",
                "abcd",
                "FAKE-shorter-secret",
                "FAKE-longer-secret-value",
                "FAKE-shorter-secret",
                "   FAKE-spaced-secret   ",
            ]
        )
    )

    assert load_secret_values(values_file) == [
        "FAKE-longer-secret-value",
        "FAKE-shorter-secret",
        "FAKE-spaced-secret",
    ]


def test_load_secret_values_never_drops_configured_values(tmp_path):
    # Regression: an earlier 1000-value cap silently dropped configured secrets
    # past the limit — a leak path. Every configured value must load AND scrub.
    values_file = tmp_path / "secret-values"
    values_file.write_text("\n".join(f"FAKE-secret-value-{i:04d}" for i in range(1005)))

    loaded = load_secret_values(values_file)

    assert len(loaded) == 1005
    assert "FAKE-secret-value-1000" in loaded
    assert scrub("leak FAKE-secret-value-1004 end", loaded) == "leak [REDACTED-SECRET] end"


def test_scrub_is_idempotent_even_with_placeholder_substring_value(tmp_path):
    # Regression: a configured value that is a substring of the replacement
    # token (e.g. "SECRET") must not nest on a second scrub pass.
    once = scrub("token abc-canary-value here", ["abc-canary-value", "SECRET"])
    twice = scrub(once, ["abc-canary-value", "SECRET"])
    assert once == twice
    assert "[REDACTED-[REDACTED-SECRET]]" not in twice
    assert "abc-canary-value" not in twice


def test_scrub_value_that_contains_the_replacement_token():
    # Regression: a configured value that embeds the literal token must not be
    # split by placeholder-masking — its prefix/suffix must not survive.
    secret = "prefix[REDACTED-SECRET]suffix"
    out = scrub(f"leak {secret} end", [secret])
    assert "prefix" not in out
    assert "suffix" not in out
    assert out == "leak [REDACTED-SECRET] end"


def test_scrub_rejects_forged_sentinel_reconstruction():
    # A forged internal sentinel in span content must NOT let the unmask step
    # reconstruct a token-containing configured secret.
    from core.redaction import _PLACEHOLDER_SENTINEL

    secret = "prefix[REDACTED-SECRET]suffix"
    forged = f"data {_PLACEHOLDER_SENTINEL} more"
    out = scrub(forged, [secret])
    assert _PLACEHOLDER_SENTINEL not in out
    assert secret not in out
    assert "[REDACTED-SECRET]" not in out  # nothing forged into a real token


def test_scrub_does_not_scrub_inside_prior_placeholder_but_catches_neighbors():
    # A short value must scrub real occurrences without touching an existing
    # placeholder, and a boundary-adjacent secret is still caught.
    out = scrub("SECRET and [REDACTED-SECRET] and abc-canary", ["SECRET", "abc-canary"])
    # bare SECRET redacted + preserved prior placeholder + abc-canary redacted
    assert out.count("[REDACTED-SECRET]") == 3
    assert "abc-canary" not in out
    assert "[REDACTED-[" not in out


def test_contains_secret_ignores_safe_placeholder_but_finds_raw_values():
    assert contains_secret("safe [REDACTED-SECRET]", ["SECRET"]) is False
    assert contains_secret("unsafe SECRET", ["SECRET"]) is True
    assert contains_secret("token=sk-abcdefghijklmnopqrstuvwxyz", []) is True


def test_load_secret_values_missing_or_unreadable_returns_empty(tmp_path, monkeypatch):
    assert load_secret_values(tmp_path / "missing") == []

    values_file = tmp_path / "secret-values"
    values_file.write_text("FAKE-secret-value")

    def raise_permission_error(*_args, **_kwargs):
        raise PermissionError("nope")

    monkeypatch.setattr("pathlib.Path.read_text", raise_permission_error)
    assert load_secret_values(values_file) == []


def test_scrub_replaces_configured_values_longest_first():
    text = "token=FAKE-long-secret-value and repeated FAKE-long-secret-value"

    assert scrub(text, ["FAKE-long-secret", "FAKE-long-secret-value"]) == (
        f"token={REPLACEMENT} and repeated {REPLACEMENT}"
    )


@pytest.mark.parametrize(
    "secret",
    [
        'FAKE-secret-with-"quote"',
        r"FAKE-secret-with-\backslash",
        "FAKE-secret-with-\n-newline",
    ],
)
def test_scrub_replaces_json_escaped_configured_values(secret):
    escaped = json.dumps(secret)[1:-1]
    assert escaped != secret

    assert scrub(f"value={escaped}", [secret]) == f"value={REPLACEMENT}"


def test_scrub_perf_smoke_1mb_100_values_no_matches():
    text = "x" * (1024 * 1024)
    values = [f"FAKE-absent-secret-value-{i:03d}" for i in range(100)]

    started = time.perf_counter()
    result = scrub(text, values)
    elapsed = time.perf_counter() - started

    assert result == text
    assert elapsed < 1.0


def test_scrub_applies_each_builtin_credential_pattern():
    examples = [
        "ak-12345678-1234-1234-1234-1234567890ab",
        "sk-abcdefghijklmnopqrstuvwxyz",
        "AIza1234567890abcdefghijklmnopqrstuv",
        "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD",
        "github_pat_1234567890abcdefghijklmnopqrstuvwxyz_ABCD",
        "xoxb-1234567890abcdefghijklmnopqrst",
        "xoxa-1234567890abcdefghijklmnopqrst",
        "xoxp-1234567890abcdefghijklmnopqrst",
        "AGE-SECRET-KEY-1ABCDEFGHIJKLMNOPQRSTUVWXYZ234567ABCDEFGHIJKLMNOPQRSTUVWXYZ2345",
        "0.12345678-1234-1234-1234-1234567890ab.AbcdefghijklmnopQRSTUVWX:ZmFrZS1id3MtdG9rZW4=",
    ]

    for example in examples:
        assert scrub(f"before {example} after", []) == f"before {REPLACEMENT} after"


def test_scrub_is_idempotent():
    text = "token=FAKE-secret-value"

    once = scrub(text, ["FAKE-secret-value"])

    assert scrub(once, ["FAKE-secret-value"]) == once


def test_scrub_handles_empty_and_none_content():
    assert scrub("", ["FAKE-secret-value"]) == ""
    assert scrub(None, ["FAKE-secret-value"]) == ""


def test_scrub_never_raises_on_bad_inputs():
    assert scrub(123, ["FAKE-secret-value"]) == ""
    assert scrub("token=FAKE-secret-value", [object()]) == "token=FAKE-secret-value"
