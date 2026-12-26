"""Negation-scope-aware structured summary extraction.

Why not just ``phrase in text``? Because clinical notes deny symptoms as
often as they assert them: "no numbness or tingling" must produce *denied*
red flags, while "no numbness but weakness" must still flag weakness.
A keyword scan gets both wrong in the dangerous direction (false alarms
that teach clinicians to ignore the flag list).

Approach (deterministic, auditable, no model):
1. Code-switched romanised Kannada/Hindi phrases are first normalised
   in place via ``app.lexicon`` ("jwara illa" -> "fever illa").
2. Every occurrence of a known phrase is classified by looking at its
   local scope: negators before it ("no", "denies", "without", "illa",
   "nahi", ...), post-posed markers after it ("numbness absent",
   "night pain resolved", "fever illa"), and historical markers
   ("history of", "previously", "last month").
3. Negation scope extends across a denial list ("denies fever, swelling
   and weakness") but is cut by contrast markers ("but", "however")
   and by a fresh affirming verb ("no numbness, reports weakness").
4. Across notes, the *latest* mention wins: a symptom affirmed in
   visit 1 and resolved in visit 2 leaves ``red_flags`` and lands in
   ``historical_red_flags``; one denied then later affirmed is flagged.

Known limits (see README): scope is a token window, not a parse tree;
family history ("mother has fever"), hypotheticals ("return if fever
develops") and phrases outside the dictionaries are not handled.
"""
from __future__ import annotations

import re

from .lexicon import expand_in_place

CONDITIONS = [
    "lower back pain", "neck pain", "shoulder impingement",
    "shoulder pain", "rotator cuff", "knee osteoarthritis", "knee pain",
    "acl reconstruction", "plantar fasciitis", "tennis elbow",
    "sciatica", "posture", "frozen shoulder", "ankle sprain",
    "hip pain", "wrist pain", "leg pain", "arm pain", "headache",
]
EXERCISES = [
    "bird dog", "dead bug", "glute bridge", "clamshell", "squat",
    "lunges", "calf raises", "wall slides", "band external rotation",
    "hamstring stretch", "cat-cow", "plank", "step-ups", "heel slides",
    "pendulum", "chin tucks",
]
RED_FLAG_PHRASES = [
    "numbness", "tingling", "weakness", "night pain", "fever",
    "bowel", "bladder", "radiating pain", "swelling", "instability",
    "locking", "giving way",
]
FOLLOW_UP_RE = re.compile(
    r"[^.!?]*(?:follow[- ]?up|review in|next (?:visit|session|appointment)"
    r"|reassess|return in)[^.!?]*[.!?]", re.IGNORECASE)

# --- scope vocabulary -------------------------------------------------------
PRE_NEGATORS = {
    "no", "not", "never", "none", "nil", "without", "denies", "denied",
    "deny", "absent", "negative", "free", "absence", "neither", "nor",
    "illa", "alla",            # Kannada: illa = no / not present
    "nahi", "nahin",           # Hindi: nahi = no / not
}
# Words that may sit between a negator and the phrase, or between items
# of a denial list, without breaking negation scope.
SCOPE_GLUE = {
    "or", "and", "any", "of", "for", "evidence", "signs", "sign",
    "symptoms", "symptom", "history", "the", "a", "an", "in", "on",
    "with", "experiencing", "having", "feeling", "report",
    "complaining", "current", "currently", "present", "further",
    "other", "associated", "from", "to", "mein", "me", "hai", "ide",
    "aur", "mattu", "haagu", "bhi", "kuda",  # Hindi/Kannada and/also
}
CONTRAST = {"but", "however", "yet", "although", "though", "except",
            "while", "whereas", "instead",
            "lekin", "magar",        # Hindi: but
            "aadre", "aadare", "parantu"}  # Kannada: but
# Finite affirming verbs: "no numbness, reports weakness" -- "reports"
# starts a fresh assertion, so the earlier "no" must not reach weakness.
AFFIRM_VERBS = {
    "reports", "reported", "complains", "presents", "has", "have",
    "shows", "notes", "noted", "developed", "develops", "experiences",
    "is", "are", "was", "were", "continues", "continue", "persists",
    "started", "start", "prescribed", "added", "keep", "progressed",
}
# Negators that normally follow the phrase they negate ("fever illa",
# "numbness absent"). They must not propagate forwards across a comma
# to the next symptom: "pair sunn nahi hai, jhanjhanahat hai" denies
# numbness only; tingling is affirmed.
POSTPOSED_ONLY = {"absent", "none", "nil", "illa", "alla", "nahi",
                  "nahin", "denied"}
# "no change in numbness": the symptom is still there; "no" negates the
# change, not the symptom.
NO_BUT_PRESENT = {"change", "improvement", "worsening", "relief",
                  "reduction", "increase", "decrease"}
POST_DENIED = {"absent", "denied", "none", "nil", "negative", "illa",
               "nahi", "nahin", "ruled"}
POST_RESOLVED = {"resolved", "gone", "subsided", "cleared", "settled",
                 "disappeared"}
HISTORICAL = {"previously", "prior", "earlier", "formerly", "past",
              "yesterday"}
HISTORICAL_PHRASES = ("history of", "last week", "last month",
                      "last year", "in the past", "used to")
RESOLVED_BEFORE = ("no longer", "resolved", "recovered from")

TOKEN_RE = re.compile(r"[a-z][a-z'-]*|,|;|:")


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _classify(before: list[str], after: list[str],
              phrase_words: set[str]) -> str:
    """Classify one occurrence: affirmed | denied | historical."""
    # "not only numbness but also weakness" affirms both.
    not_only = before[-2:] == ["not", "only"]

    # --- post-posed markers (next ~4 tokens, cut at contrast) ---
    window = after[:4]
    for i, tok in enumerate(window):
        if tok in CONTRAST or tok == ";":
            window = window[:i]
            break
        if tok in {"and", "or", "aur", "mattu"} and (
                {"hai", "ide", "present", "is", "persists"}
                & set(window[:i])):
            # "lower back pain hai aur fever nahi hai": the "nahi"
            # belongs to fever; back pain was already affirmed ("hai").
            window = window[:i]
            break
        if tok == ",":
            # "numbness, absent" still counts; but a comma normally
            # starts a new clause ("lower back pain ide, fever illa"
            # must not deny the back pain, "weakness, no numbness"
            # must not deny the weakness).
            nxt = window[i + 1] if i + 1 < len(window) else None
            if not (i == 0 and nxt in POST_DENIED | POST_RESOLVED):
                window = window[:i]
                break
    if not not_only:
        if any(t in POST_RESOLVED for t in window):
            return "historical"
        if "no" in window and "longer" in window:
            return "historical"
        if any(t in POST_DENIED for t in window):
            return "denied"
        if "not" in window[:2]:  # "numbness not present/reported"
            return "denied"
        # "fever last month" (but not "fever since yesterday" = current)
        after_text = " ".join(after[:5])
        if "since" not in after[:3] and any(
                p in after_text
                for p in ("last week", "last month", "last year")):
            return "historical"

    # --- resolved / historical phrasing before, in this clause only ---
    # Tokens after the last contrast marker (which may be the final
    # token: "no longer has tingling, but weakness ...").
    cut = max((i for i, t in enumerate(before) if t in CONTRAST),
              default=-1)
    tail = " ".join(before[cut + 1:])
    if any(p in tail for p in RESOLVED_BEFORE):
        return "historical"
    # "fever last month, now weakness": "now" resets to current, and
    # "numbness since yesterday" is a current symptom with an onset.
    if "since" not in before[-4:] and not (
            {"now", "currently", "today"} & set(before[-3:])):
        if any(p in " ".join(before[-6:]) for p in HISTORICAL_PHRASES):
            return "historical"
        if any(t in HISTORICAL for t in before[-4:]):
            return "historical"

    # --- pre-posed negation, scanning backwards through the scope ---
    if not_only:
        return "affirmed"
    steps, i = 0, len(before) - 1
    crossed_connector = False
    while i >= 0 and steps < 10:
        tok = before[i]
        if tok in CONTRAST or tok == ";" or tok in AFFIRM_VERBS:
            break
        if tok in {",", "or", "and", "nor"}:
            crossed_connector = True
        if tok in PRE_NEGATORS:
            if tok in POSTPOSED_ONLY and crossed_connector:
                break  # it negated the previous item, not this one
            nxt = before[i + 1] if i + 1 < len(before) else None
            if tok == "no" and nxt in NO_BUT_PRESENT:
                return "affirmed"
            if tok == "not" and nxt == "without":  # double negative
                return "affirmed"
            if tok == "without" and i > 0 and before[i - 1] == "not":
                return "affirmed"  # "not without numbness"
            if tok == "negative" and crossed_connector and nxt != "for":
                break  # "fever negative, weakness present"
            return "denied"
        if tok in SCOPE_GLUE or tok == "," or tok in phrase_words:
            i -= 1
            steps += 1
            continue
        # Another content word can still be part of a denial list
        # ("denies fever, swelling and weakness": scanning back from
        # weakness passes swelling) -- but only if a list connector
        # sits between it and the phrase.
        if any(t in {",", "or", "and", "nor"} for t in before[i + 1:]):
            i -= 1
            steps += 1
            continue
        break
    return "affirmed"


def _occurrences(text: str, phrases: list[str]) -> list[tuple[str, str]]:
    """(phrase, classification) for every occurrence, in text order."""
    lowered = text.lower()
    spans, start = [], 0
    for m in re.finditer(r"[.!?\n]", lowered):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(lowered)))

    phrase_words: set[str] = set()
    for p in phrases:
        phrase_words.update(p.split())

    results: list[tuple[int, str, str]] = []
    claimed: list[tuple[int, int]] = []
    for phrase in sorted(phrases, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(phrase)}(?:e?s)?\b", lowered):
            if any(m.start() < end and m.end() > s for s, end in claimed):
                continue
            claimed.append((m.start(), m.end()))
            span = next((s, e) for s, e in spans if s <= m.start() <= e)
            before = _tokens(lowered[span[0]:m.start()])
            after = _tokens(lowered[m.end():span[1]])
            results.append((m.start(), phrase,
                            _classify(before, after, phrase_words)))
    results.sort()
    return [(phrase, cls) for _, phrase, cls in results]


def _latest_states(note_texts: list[str],
                   phrases: list[str]) -> dict[str, str]:
    """Latest classification per phrase across notes, in ingest order."""
    states: dict[str, str] = {}
    for text in note_texts:
        expanded, _ = expand_in_place(text)
        for phrase, cls in _occurrences(expanded, phrases):
            states[phrase] = cls  # later mention overrides earlier
    return states


def _ordered(states: dict[str, str], phrases: list[str],
             wanted: str) -> list[str]:
    return [p for p in phrases if states.get(p) == wanted]


def summarise(note_texts: list[str]) -> dict[str, list[str]]:
    joined = "\n".join(note_texts)
    follow_up = list(dict.fromkeys(
        m.strip() for m in FOLLOW_UP_RE.findall(joined)))

    conditions = _latest_states(note_texts, CONDITIONS)
    red_flags = _latest_states(note_texts, RED_FLAG_PHRASES)
    # Exercises: affirmed only; "avoid/stop/skip squat" acts as negation.
    exercise_texts = [re.sub(r"\b(avoid|stop|discontinue|skip)\b", "no",
                             t, flags=re.IGNORECASE)
                      for t in note_texts]
    exercises = _latest_states(exercise_texts, EXERCISES)

    return {
        "conditions": _ordered(conditions, CONDITIONS, "affirmed"),
        "exercises": _ordered(exercises, EXERCISES, "affirmed"),
        "red_flags": _ordered(red_flags, RED_FLAG_PHRASES, "affirmed"),
        # Backward-compatible additions: older clients ignore these.
        "denied_red_flags": _ordered(red_flags, RED_FLAG_PHRASES,
                                     "denied"),
        "historical_red_flags": _ordered(red_flags, RED_FLAG_PHRASES,
                                         "historical"),
        "follow_up": follow_up,
    }
