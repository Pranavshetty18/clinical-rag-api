"""PII redaction applied BEFORE storage, so raw identifiers never persist.

This is a baseline, not a compliance solution: regexes miss names that are
not on the configured list, misspellings, and indirect identifiers. A real
clinical system needs a proper de-identification pipeline and review.
"""
from __future__ import annotations

import os
import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Indian mobile (+91 / 0 prefix, optional spaces/hyphens) and generic
# international numbers. Deliberately conservative to avoid eating dates
# or exercise reps like "3 sets of 10".
PHONE_RE = re.compile(
    r"(?:\+91[\s-]?|(?<!\d)0)?[6-9]\d{4}[\s-]?\d{5}\b"
    r"|\+\d{1,3}[\s-]\d{3,4}[\s-]\d{3,4}[\s-]?\d{0,4}\b"
)


def configured_names() -> list[str]:
    """Names to redact, from REDACT_NAMES='Name One,Name Two'."""
    raw = os.getenv("REDACT_NAMES", "")
    return [n.strip() for n in raw.split(",") if n.strip()]


def redact(text: str, names: list[str] | None = None) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    for name in names if names is not None else configured_names():
        # Whole-word, case-insensitive; also redact each name part alone
        # (e.g. just the first name appearing later in the note).
        for part in {name, *name.split()}:
            if len(part) > 2:
                text = re.sub(rf"\b{re.escape(part)}\b", "[REDACTED_NAME]",
                              text, flags=re.IGNORECASE)
    return text
