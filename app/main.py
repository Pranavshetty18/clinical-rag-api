"""Clinical notes RAG API — synthetic data only, not for clinical use.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException

from .lexicon import expand_in_place, expand_query
from .redaction import redact
from .retrieval import Chunk, TfidfIndex, chunk_text
from .schemas import (AskRequest, AskResponse, Citation, IngestRequest,
                      IngestResponse, SummaryResponse)
from .summary import summarise

DISCLAIMER = ("Synthetic-data demo. Not medical advice and not for "
              "clinical use.")
# Below this cosine score we say "not enough evidence" instead of
# stitching together weakly related chunks.
MIN_SCORE = 0.05

app = FastAPI(title="Clinical RAG API (synthetic demo)", version="0.1.0")

# In-memory store: patient_id -> list of redacted note texts.
# Swap for MongoDB/Postgres in a real system (see README roadmap).
NOTES: dict[str, list[str]] = {}
INDEX = TfidfIndex()


def _ingest(patient_id: str, notes: list) -> IngestResponse:
    note_ids, new_chunks = [], []
    for note in notes:
        note_id = note.note_id or f"note-{uuid.uuid4().hex[:8]}"
        clean = redact(note.text)  # redact BEFORE storage
        NOTES.setdefault(patient_id, []).append(clean)
        for i, piece in enumerate(chunk_text(clean)):
            # Index the lexicon-expanded form (romanised Kannada/Hindi
            # symptom phrases -> canonical English) so English queries
            # find code-switched notes; citations quote the original.
            expanded, _ = expand_in_place(piece)
            new_chunks.append(Chunk(chunk_id=f"{note_id}#{i}",
                                    note_id=note_id,
                                    patient_id=patient_id, text=piece,
                                    index_text=expanded))
        note_ids.append(note_id)
    INDEX.add(new_chunks)
    return IngestResponse(patient_id=patient_id,
                          notes_ingested=len(notes),
                          chunks_indexed=len(new_chunks),
                          note_ids=note_ids)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "patients": len(NOTES),
            "chunks_indexed": len(INDEX.chunks)}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    return _ingest(req.patient_id, req.notes)


@app.post("/demo/load-sample", response_model=list[IngestResponse])
def load_sample() -> list[IngestResponse]:
    """Load data/sample_notes.json (fictional patients) for a quick demo."""
    path = Path(__file__).resolve().parent.parent / "data" / "sample_notes.json"
    payload = json.loads(path.read_text())
    return [_ingest_validated(p) for p in payload["patients"]]


def _ingest_validated(patient: dict) -> IngestResponse:
    req = IngestRequest(patient_id=patient["patient_id"],
                        notes=patient["notes"])
    return _ingest(req.patient_id, req.notes)


def compose_answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
    """Extractive answer: quote the most relevant sentences, no LLM needed.

    TODO(optional LLM hook): replace this with a call to an LLM given the
    retrieved chunks as context, instructed to answer only from them and
    cite chunk_ids. Keep the extractive path as the no-API-key fallback,
    and validate the LLM output against AskResponse before returning.
    """
    if not hits or hits[0][1] < MIN_SCORE:
        return ("Not enough evidence in the ingested notes to answer "
                "this question.")
    sentences: list[str] = []
    query_words = set(re.findall(r"[a-z]{3,}", question.lower()))
    for chunk, _score in hits:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
            overlap = query_words & set(
                re.findall(r"[a-z]{3,}", sentence.lower()))
            if overlap and sentence not in sentences:
                sentences.append(sentence)
    if not sentences:
        sentences = [hits[0][0].text]
    return " ".join(sentences[:3])


# Generic words that must not, on their own, count as evidence. Without
# this gate, "What insulin dosage was prescribed for diabetes?" matches
# a back-pain note purely on "prescribed" and answers irrelevantly
# instead of abstaining (caught by eval case abs-01).
GENERIC_QUERY_WORDS = {
    "what", "when", "where", "which", "who", "how", "was", "were",
    "the", "for", "and", "with", "patient", "fictional", "prescribed",
    "prescribe", "reported", "reports", "report", "given", "does",
    "did", "has", "have", "any", "about", "contact", "review",
    "follow", "daily", "exercises", "exercise",
}


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def has_content_overlap(question: str,
                        hits: list[tuple[Chunk, float]]) -> bool:
    """True iff a non-generic query term appears in a retrieved chunk.

    Lexical grounding gate for abstention: TF-IDF score alone is fooled
    by generic-word overlap. Trade-off: a synonym-only question with no
    shared vocabulary ("lumbar" vs "lower back") abstains -- honest
    failure over a confident irrelevant answer, and exactly what an
    embeddings upgrade would need to beat on this eval set.
    """
    terms = {_stem(w) for w in re.findall(r"[a-z]{3,}", question.lower())
             if w not in GENERIC_QUERY_WORDS}
    if not terms:
        return bool(hits)
    chunk_terms: set[str] = set()
    for chunk, _score in hits:
        text = chunk.index_text or chunk.text
        chunk_terms.update(_stem(w)
                           for w in re.findall(r"[a-z]{3,}", text.lower()))
    return bool(terms & chunk_terms)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if req.patient_id is not None and req.patient_id not in NOTES:
        raise HTTPException(status_code=404,
                            detail=f"Unknown patient_id: {req.patient_id}")
    # Transparent code-switch query expansion: canonical English terms
    # are appended for romanised Kannada/Hindi phrases, and the exact
    # expansions are returned in the response (query_expansions).
    expanded_question, expansions = expand_query(req.question)
    hits = INDEX.search(expanded_question, top_k=req.top_k,
                        patient_id=req.patient_id)
    if hits and not has_content_overlap(expanded_question, hits):
        hits = []  # generic-word overlap only: abstain, don't guess
    citations = [
        Citation(note_id=c.note_id, chunk_id=c.chunk_id,
                 patient_id=c.patient_id, snippet=c.text,
                 score=round(score, 4))
        for c, score in hits if score >= MIN_SCORE
    ]
    # Heuristic only: top cosine score, lightly boosted when several
    # chunks agree. Not a calibrated probability — say so in interviews.
    confidence = 0.0
    if citations:
        confidence = min(0.95, citations[0].score
                         + 0.05 * (len(citations) - 1))
    return AskResponse(answer=compose_answer(expanded_question, hits),
                       citations=citations,
                       confidence=round(confidence, 3),
                       query_expansions=expansions,
                       disclaimer=DISCLAIMER)


@app.get("/notes/{patient_id}/summary", response_model=SummaryResponse)
def summary(patient_id: str) -> SummaryResponse:
    if patient_id not in NOTES:
        raise HTTPException(status_code=404,
                            detail=f"Unknown patient_id: {patient_id}")
    fields = summarise(NOTES[patient_id])
    return SummaryResponse(patient_id=patient_id,
                           note_count=len(NOTES[patient_id]),
                           disclaimer=DISCLAIMER, **fields)
