"""Transparent romanised Kannada/Hindi symptom lexicon (synthetic demo).

This is deliberately NOT a language model and NOT a translator. It is a
small, hand-written, auditable table of romanised (Latin-script) symptom
phrases a Bengaluru physiotherapy patient might plausibly type, each mapped
to the canonical English phrase the rest of the pipeline already knows.
Every mapping can be read, challenged and deleted in one place -- that is
the point. It will miss other spellings, other dialects, native-script
(Kannada/Devanagari) text, and anything outside this table.

Romanisation is not standardised, so common spelling variants are listed
explicitly (e.g. Kannada ಬೆನ್ನು ನೋವು "back pain" appears as ``bennu novu``,
``bennu noovu`` and ``benno novu``). Variants are data, not inference.

Two uses, both transparent:
* ``expand_in_place`` replaces a matched phrase with its canonical English
  phrase, leaving surrounding words (negators like Kannada ``illa`` /
  Hindi ``nahi``) untouched so negation scope still works:
  "jwara illa" -> "fever illa" -> fever is *denied*, not flagged.
* ``expand_query`` appends canonical terms to a retrieval query and
  reports exactly what was added, so the API can show its working.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class LexiconEntry:
    phrase: str        # romanised phrase as typed
    language: str      # "kannada" | "hindi"
    canonical: str     # English phrase used by summary/retrieval
    gloss: str         # literal-ish meaning, for human audit


# Canonical targets must exist in summary.CONDITIONS / RED_FLAG_PHRASES
# (a test enforces this, so the table cannot silently drift).
LEXICON: tuple[LexiconEntry, ...] = (
    # --- Kannada (romanised) ---
    LexiconEntry("bennu novu", "kannada", "lower back pain", "back pain"),
    LexiconEntry("bennu noovu", "kannada", "lower back pain", "back pain"),
    LexiconEntry("benno novu", "kannada", "lower back pain", "back pain"),
    LexiconEntry("kuttige novu", "kannada", "neck pain", "neck pain"),
    LexiconEntry("kuthige novu", "kannada", "neck pain", "neck pain"),
    LexiconEntry("mandi novu", "kannada", "knee pain", "knee pain"),
    LexiconEntry("bhuja novu", "kannada", "shoulder pain", "shoulder pain"),
    LexiconEntry("kaalu novu", "kannada", "leg pain", "leg pain"),
    LexiconEntry("kai novu", "kannada", "arm pain", "arm/hand pain"),
    LexiconEntry("tale novu", "kannada", "headache", "head pain"),
    LexiconEntry("jwara", "kannada", "fever", "fever"),
    LexiconEntry("oota", "kannada", "swelling", "swelling (also: a meal)"),
    LexiconEntry("balheenate", "kannada", "weakness", "weakness"),
    # --- Hindi (romanised) ---
    LexiconEntry("kamar dard", "hindi", "lower back pain", "waist/back pain"),
    LexiconEntry("kamar me dard", "hindi", "lower back pain", "pain in waist"),
    LexiconEntry("kamar mein dard", "hindi", "lower back pain", "pain in waist"),
    LexiconEntry("gardan dard", "hindi", "neck pain", "neck pain"),
    LexiconEntry("ghutne ka dard", "hindi", "knee pain", "knee pain"),
    LexiconEntry("ghutna dard", "hindi", "knee pain", "knee pain"),
    LexiconEntry("kandhe ka dard", "hindi", "shoulder pain", "shoulder pain"),
    LexiconEntry("kandha dard", "hindi", "shoulder pain", "shoulder pain"),
    LexiconEntry("pair mein dard", "hindi", "leg pain", "pain in leg/foot"),
    LexiconEntry("pair me dard", "hindi", "leg pain", "pain in leg/foot"),
    LexiconEntry("sar dard", "hindi", "headache", "head pain"),
    LexiconEntry("bukhar", "hindi", "fever", "fever"),
    LexiconEntry("sujan", "hindi", "swelling", "swelling"),
    LexiconEntry("kamzori", "hindi", "weakness", "weakness"),
    LexiconEntry("pair sunn", "hindi", "numbness", "leg/foot numb"),
    LexiconEntry("sunn padna", "hindi", "numbness", "going numb"),
    LexiconEntry("jhanjhanahat", "hindi", "tingling", "tingling/pins-and-needles"),
    LexiconEntry("jhunjhunahat", "hindi", "tingling", "tingling (variant)"),
)

# Longest phrase first so "kamar mein dard" wins over any shorter overlap.
_SORTED = sorted(LEXICON, key=lambda e: len(e.phrase), reverse=True)
_PATTERNS = [
    (entry, re.compile(rf"\b{re.escape(entry.phrase)}\b", re.IGNORECASE))
    for entry in _SORTED
]


def find_matches(text: str) -> list[LexiconEntry]:
    """Lexicon entries present in *text*, in table (longest-first) order."""
    return [entry for entry, pat in _PATTERNS if pat.search(text)]


def expand_in_place(text: str) -> tuple[str, list[LexiconEntry]]:
    """Replace romanised phrases with canonical English, in place.

    Surrounding words are preserved, so "kamar dard hai, jwara illa"
    becomes "lower back pain hai, fever illa" and the negation engine
    still sees the Kannada negator next to the canonical term.
    """
    matched: list[LexiconEntry] = []
    out = text
    for entry, pat in _PATTERNS:
        out, n = pat.subn(entry.canonical, out)
        if n:
            matched.append(entry)
    return out, matched


def expand_query(question: str) -> tuple[str, list[str]]:
    """Append canonical terms for any lexicon phrase in the query.

    Returns (expanded_query, human-readable expansion notes) so callers
    can surface exactly what was added instead of silently rewriting.
    """
    matched = find_matches(question)
    if not matched:
        return question, []
    additions = sorted({e.canonical for e in matched})
    notes = [f"{e.phrase} ({e.language}) -> {e.canonical}"
             for e in matched]
    return question + " " + " ".join(additions), notes
