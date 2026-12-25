"""Rule-based structured summary extraction.

Keyword dictionaries are intentionally small and transparent: you can see
exactly why something was extracted. The upgrade path is an LLM with
structured output validated against the same SummaryResponse schema,
plus an eval set to measure extraction precision/recall.
"""
from __future__ import annotations

import re

CONDITIONS = [
    "lower back pain", "neck pain", "shoulder impingement",
    "rotator cuff", "knee osteoarthritis", "acl reconstruction",
    "plantar fasciitis", "tennis elbow", "sciatica", "posture",
    "frozen shoulder", "ankle sprain", "hip pain", "wrist pain",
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


def _found(text: str, phrases: list[str]) -> list[str]:
    lowered = text.lower()
    return [p for p in phrases if p in lowered]


def summarise(note_texts: list[str]) -> dict[str, list[str]]:
    joined = "\n".join(note_texts)
    follow_up = [m.strip() for m in FOLLOW_UP_RE.findall(joined)]
    # De-duplicate, keep order.
    follow_up = list(dict.fromkeys(follow_up))
    return {
        "conditions": _found(joined, CONDITIONS),
        "exercises": _found(joined, EXERCISES),
        "red_flags": _found(joined, RED_FLAG_PHRASES),
        "follow_up": follow_up,
    }
