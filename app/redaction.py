"""PII redaction applied BEFORE storage, so raw identifiers never persist.

Covers plain emails/phones plus common obfuscations people actually type:
spaced-out digits ("9 8 7 6 5 ..."), digit words ("nine eight seven ..."),
grouped numbers ("98 765 43210", "(+91) 98765-43210") and spelled-out
emails ("asha dot verma at example dot com", "asha [at] example [dot] com").

This is a baseline, not a compliance solution: regexes miss names that are
not on the configured list, misspellings, and indirect identifiers. A real
clinical system needs a proper de-identification pipeline and review.
Only claim the variants the eval harness (scripts/evaluate.py) proves.
"""
from __future__ import annotations

import os
import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Spelled-out email: "asha dot verma at example dot com",
# "asha[at]example[dot]com", "asha (at) example (dot) com",
# "asha @ example . com". The local part may itself contain "dot".
_AT = r"(?:\s*(?:@|\[at\]|\(at\)|\bat\b)\s*)"
_DOT = r"(?:\s*(?:\.|\[dot\]|\(dot\)|\bdot\b)\s*)"
# TLD allow-list stops ordinary prose ("review at home. Come back")
# being eaten as a spelled-out email.
OBFUSCATED_EMAIL_RE = re.compile(
    rf"\b[A-Za-z0-9_%+-]+(?:{_DOT}[A-Za-z0-9_%+-]+)*"
    rf"{_AT}[A-Za-z0-9-]+(?:{_DOT}[A-Za-z0-9-]+)*"
    rf"{_DOT}(?:com|in|org|net|co|io|edu|gov|info|me|ac)\b",
    re.IGNORECASE,
)

# Candidate phone: digit groups separated by space/hyphen/dot, optional
# +91 / 91 / 0 prefix, or fully spaced single digits. Candidates are
# validated by digit count in _phone_sub so dates ("2026-11-03"), reps
# ("3 sets of 10") and short codes survive.
PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:(?:\(\+?91\)|\+91|91|0)[\s.\-]?)?"
    r"(?:\d[\s.\-]?){9}\d(?!\d)"
    r"|(?<!\d)\+\d{1,3}[\s-]\d{3,4}[\s-]\d{3,4}[\s-]?\d{0,4}\b"
)

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9",
}
# Ten or more consecutive digit words: "nine eight seven six five ...".
DIGIT_WORDS_RE = re.compile(
    r"\b(?:" + "|".join(_DIGIT_WORDS) + r")"
    r"(?:[\s,\-]+(?:" + "|".join(_DIGIT_WORDS) + r")){9,}\b",
    re.IGNORECASE,
)


def _is_indian_mobile(digits: str) -> bool:
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return len(digits) == 10 and digits[0] in "6789"


def _phone_sub(match: re.Match) -> str:
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    if raw.strip().startswith("+") and not digits.startswith("91"):
        return "[REDACTED_PHONE]"  # generic international form
    return "[REDACTED_PHONE]" if _is_indian_mobile(digits) else raw


def _digit_words_sub(match: re.Match) -> str:
    words = re.findall(r"[a-z]+", match.group(0).lower())
    digits = "".join(_DIGIT_WORDS[w] for w in words)
    return "[REDACTED_PHONE]" if _is_indian_mobile(digits) else match.group(0)


def configured_names() -> list[str]:
    """Names to redact, from REDACT_NAMES='Name One,Name Two'."""
    raw = os.getenv("REDACT_NAMES", "")
    return [n.strip() for n in raw.split(",") if n.strip()]


def redact(text: str, names: list[str] | None = None) -> str:
    # Order matters: spelled-out email first (it contains "dot"/"at"
    # words), then plain email, then digit-word and numeric phones.
    text = OBFUSCATED_EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = DIGIT_WORDS_RE.sub(_digit_words_sub, text)
    text = PHONE_CANDIDATE_RE.sub(_phone_sub, text)
    for name in names if names is not None else configured_names():
        # Whole-word, case-insensitive; also redact each name part alone
        # (e.g. just the first name appearing later in the note).
        for part in {name, *name.split()}:
            if len(part) > 2:
                text = re.sub(rf"\b{re.escape(part)}\b", "[REDACTED_NAME]",
                              text, flags=re.IGNORECASE)
    return text
