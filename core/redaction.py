#!/usr/bin/env python3
"""Secret-value redaction for span content."""

import json
import re
from pathlib import Path
from typing import NamedTuple, Pattern

REPLACEMENT = "[REDACTED-SECRET]"
# Private sentinel (NUL-bracketed) that cannot occur in real span text; used to
# park already-emitted REPLACEMENT tokens during a scrub so a configured value
# that is a substring of the token can't nest placeholders on a second pass.
_PLACEHOLDER_SENTINEL = "\x00\x01REDACTED\x01\x00"
DEFAULT_SECRET_VALUES_FILE = Path.home() / ".arize" / "harness" / "secret-values"

_MIN_SECRET_LENGTH = 5
# Values are compiled into alternation regexes in chunks so a large secret
# store stays fast WITHOUT ever dropping a configured value (dropping = leak).
_VALUE_CHUNK_SIZE = 2000
_BUILTIN_PATTERNS = [
    re.compile(r"ak-[a-f0-9-]{30,}"),
    re.compile(r"sk-[A-Za-z0-9-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"xox[bap]-[A-Za-z0-9-]{20,}"),
    re.compile(r"AGE-SECRET-KEY-1[A-Z0-9]{50,}"),
    re.compile(r"0\.[a-f0-9-]{30,}\.[A-Za-z0-9_-]{20,}:[A-Za-z0-9+/=]+"),
]


class SecretMatchers(NamedTuple):
    values: tuple[str, ...]
    shortest: int
    patterns: tuple[Pattern[str], ...]
    # configured values that themselves contain the REPLACEMENT token — scrubbed
    # on the raw text before masking so they can't be split by the sentinel step
    placeholder_values: tuple[str, ...]


_EMPTY_SECRET_MATCHERS = SecretMatchers((), 0, (), ())


def load_secret_values(path) -> list[str]:
    """Load newline-delimited secret values, longest first.

    Missing, unreadable, malformed, or otherwise surprising inputs fail open:
    callers still get pattern-based scrubbing and hooks keep running.
    """
    try:
        if not path:
            return []
        seen = set()
        values = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if len(value) < _MIN_SECRET_LENGTH or value in seen:
                continue
            seen.add(value)
            values.append(value)
        return sorted(values, key=len, reverse=True)
    except Exception:
        return []


def prepare_secret_values(values) -> SecretMatchers:
    """Normalize configured secret values and JSON-escaped variants once.

    Every configured value is compiled (never dropped — a dropped value is a
    leak). Large stores are chunked into multiple alternation regexes so match
    time stays linear without an unbounded single pattern.
    """
    try:
        if isinstance(values, SecretMatchers):
            return values

        raw_seen: set[str] = set()
        match_seen: set[str] = set()
        match_values: list[str] = []

        for value in values or []:
            if not isinstance(value, str) or not value or value in raw_seen:
                continue
            raw_seen.add(value)

            variants = [value]
            escaped = json.dumps(value)[1:-1]
            if escaped != value:
                variants.append(escaped)

            for variant in variants:
                if variant and variant not in match_seen:
                    match_seen.add(variant)
                    match_values.append(variant)

        if not match_values:
            return _EMPTY_SECRET_MATCHERS

        ordered = tuple(sorted(match_values, key=len, reverse=True))
        shortest = min(len(value) for value in ordered)
        placeholder_values = tuple(v for v in ordered if REPLACEMENT in v)
        patterns = []
        for start in range(0, len(ordered), _VALUE_CHUNK_SIZE):
            chunk = ordered[start : start + _VALUE_CHUNK_SIZE]
            try:
                patterns.append(re.compile("|".join(re.escape(v) for v in chunk)))
            except Exception:
                patterns = []  # fall back to literal replace in scrub()
                break
        return SecretMatchers(ordered, shortest, tuple(patterns), placeholder_values)
    except Exception:
        return _EMPTY_SECRET_MATCHERS


def _scrub_segment(text: str, matchers: SecretMatchers) -> str:
    redacted = text
    if matchers.values and len(redacted) >= matchers.shortest:
        if matchers.patterns:
            for pattern in matchers.patterns:
                redacted = pattern.sub(REPLACEMENT, redacted)
        else:
            for value in matchers.values:
                redacted = redacted.replace(value, REPLACEMENT)
    for pattern in _BUILTIN_PATTERNS:
        redacted = pattern.sub(REPLACEMENT, redacted)
    return redacted


def scrub(text: str, values) -> str:
    """Replace configured values and built-in credential patterns in text.

    Idempotent: already-emitted REPLACEMENT tokens are parked behind a private
    sentinel during scrubbing, so a double-scrub (redact_content() then
    build_span()) can't nest placeholders even when a configured value is a
    substring of the token. A configured value that itself *contains* the token
    is still scrubbed (handled on the raw text first), so nothing is skipped.
    """
    try:
        if text is None:
            return ""
        if not isinstance(text, str):
            return ""
        if not text:
            return text

        matchers = prepare_secret_values(values)

        # 0. The sentinel is private to this function. Strip any forged copy from
        #    the input so the later unmask step can't be tricked into synthesizing
        #    a REPLACEMENT token (and reconstructing a token-containing secret).
        if _PLACEHOLDER_SENTINEL in text:
            text = text.replace(_PLACEHOLDER_SENTINEL, "")

        # 1. Configured values that embed the literal token: replace on raw text
        #    before masking, so the sentinel step can't split them.
        for value in matchers.placeholder_values:
            text = text.replace(value, REPLACEMENT)

        # 2. Park existing placeholders so nothing matches inside them.
        masked = text.replace(REPLACEMENT, _PLACEHOLDER_SENTINEL) if REPLACEMENT in text else text

        # 3. Scrub the placeholder-free text, then restore the placeholders.
        scrubbed = _scrub_segment(masked, matchers)
        if _PLACEHOLDER_SENTINEL in scrubbed:
            scrubbed = scrubbed.replace(_PLACEHOLDER_SENTINEL, REPLACEMENT)
        return scrubbed
    except Exception:
        return text if isinstance(text, str) else ""


def contains_secret(text: str, values) -> bool:
    """Return whether text still contains a configured or built-in secret.

    Existing replacement tokens are masked before scanning so a configured
    value such as ``SECRET`` does not match the safe
    ``[REDACTED-SECRET]`` placeholder itself. Scanner failures are unsafe and
    therefore fail closed.
    """
    try:
        if not isinstance(text, str):
            return True
        matchers = prepare_secret_values(values)
        probe = text.replace(REPLACEMENT, "\x00")
        if any(value in probe for value in matchers.values):
            return True
        return any(pattern.search(probe) for pattern in _BUILTIN_PATTERNS)
    except Exception:
        return True
