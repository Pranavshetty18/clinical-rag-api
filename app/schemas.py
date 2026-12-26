"""Pydantic schemas: every request/response shape lives here."""
from __future__ import annotations

import re
from datetime import date as Date

from pydantic import BaseModel, Field, field_validator

PATIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_patient_id(v: str) -> str:
    if not PATIENT_ID_RE.match(v):
        raise ValueError("patient_id must be 1-64 chars of [A-Za-z0-9_-]")
    return v


class NoteIn(BaseModel):
    note_id: str | None = Field(default=None, max_length=64)
    date: Date | None = None
    author_role: str = Field(default="clinician", max_length=64)
    text: str = Field(min_length=10, max_length=20_000)


class IngestRequest(BaseModel):
    patient_id: str
    notes: list[NoteIn] = Field(min_length=1, max_length=100)

    _validate = field_validator("patient_id")(_check_patient_id)


class IngestResponse(BaseModel):
    patient_id: str
    notes_ingested: int
    chunks_indexed: int
    note_ids: list[str]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1_000)
    patient_id: str | None = None  # omit to search across all patients
    top_k: int = Field(default=3, ge=1, le=10)

    _validate = field_validator("patient_id")(
        lambda v: _check_patient_id(v) if v is not None else v
    )


class Citation(BaseModel):
    note_id: str
    chunk_id: str
    patient_id: str
    snippet: str
    score: float = Field(description="TF-IDF cosine similarity, 0-1")


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(
        description="Heuristic from top retrieval score; NOT calibrated"
    )
    # Transparent code-switch expansion, e.g.
    # ["kamar dard (hindi) -> lower back pain"]. Empty if none applied.
    query_expansions: list[str] = Field(default_factory=list)
    disclaimer: str


class SummaryResponse(BaseModel):
    patient_id: str
    note_count: int
    conditions: list[str]
    exercises: list[str]
    red_flags: list[str]
    # Added fields (backward compatible): red flags explicitly denied
    # ("no numbness") and ones resolved/historical ("night pain
    # resolved"), kept separate from currently affirmed red_flags.
    denied_red_flags: list[str] = Field(default_factory=list)
    historical_red_flags: list[str] = Field(default_factory=list)
    follow_up: list[str]
    disclaimer: str
