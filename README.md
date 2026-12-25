# Clinical RAG API (synthetic demo)

A small, runnable retrieval-augmented QA service over **fictional**
physiotherapy/clinical notes: ingest notes, ask questions, get extractive
answers **with citations**, and pull a structured per-patient summary.

> ⚠️ **Synthetic data only. Not medical advice, not for clinical use.**
> Every patient in `data/sample_notes.json` is invented. Never put real
> patient data into this demo.

Built as a learning project for healthcare-AI / ML internship applications
(FastAPI + structured outputs + retrieval + PII redaction). It runs with
**no external API key and no LLM**: retrieval is TF-IDF and answers are
composed extractively from the retrieved chunks.

## Architecture

```
                ┌────────────────────────────────────────────┐
  POST /ingest  │  redact PII ──► chunk by sentence          │
 ─────────────► │        │                                   │
                │        ▼                                   │
                │  in-memory store      TF-IDF index         │
                │  patient_id ─► notes  (sklearn, cosine)    │
                │        │                    ▲              │
  POST /ask     │        │     query ─────────┘              │
 ─────────────► │        ▼                                   │
                │  top-k chunks ─► extractive answer +       │
                │                  citations + confidence    │
                │                                            │
  GET /notes/   │  rule-based extraction ─► conditions,      │
  {id}/summary  │  exercises, red_flags, follow_up           │
 ─────────────► └────────────────────────────────────────────┘
```

| File | What it does |
|---|---|
| `app/main.py` | FastAPI app, endpoints, extractive answer composition |
| `app/schemas.py` | Pydantic request/response models + validation |
| `app/redaction.py` | Email / phone / configured-name redaction, before storage |
| `app/retrieval.py` | Sentence chunking + TF-IDF index (`add` / `search`) |
| `app/summary.py` | Keyword-based structured summary extraction |
| `data/sample_notes.json` | 3 fictional patients, 5 notes |
| `tests/test_api.py` | pytest + FastAPI TestClient |

## Run it locally

```bash
cd clinical-rag-api
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + pytest/httpx
python -m pytest -q                   # tests first — all should pass
uvicorn app.main:app --reload         # http://127.0.0.1:8000/docs
```

Optional: `REDACT_NAMES="Jane Doe,John Smith" uvicorn app.main:app`
adds names to the redaction list (emails and phone numbers are always
redacted).

Docker:

```bash
docker build -t clinical-rag-api .
docker run -p 8000:8000 clinical-rag-api
```

## Example calls

```bash
# 1. Load the fictional sample patients
curl -X POST http://127.0.0.1:8000/demo/load-sample

# 2. Or ingest your own (synthetic!) note
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"patient_id":"patient-009","notes":[{"text":"Fictional patient with tennis elbow. Prescribed wrist extensor stretches and grip work. Review in two weeks."}]}'

# 3. Ask — answer comes with citations to the exact note chunks
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"patient_id":"patient-001","question":"What exercises were prescribed for lower back pain?"}'

# 4. Structured summary
curl http://127.0.0.1:8000/notes/patient-001/summary

# 5. Health
curl http://127.0.0.1:8000/health
```

`/ask` returns `{answer, citations[{note_id, chunk_id, patient_id,
snippet, score}], confidence, disclaimer}`. If retrieval finds nothing
relevant it says so instead of guessing.

Example `/ask` response (actual output from the sample data, trimmed):

```json
{
  "answer": "Fictional patient reports lower back pain for six weeks, worse after long sitting at a desk. Pain is localised to the lumbar region and eases with walking. Started a home programme of bird dog, dead bug and glute bridge exercises, three sets daily.",
  "citations": [
    {
      "note_id": "p1-visit-1",
      "chunk_id": "p1-visit-1#0",
      "patient_id": "patient-001",
      "snippet": "Fictional patient reports lower back pain for six weeks, …",
      "score": 0.1776
    }
  ],
  "confidence": 0.228,
  "disclaimer": "Synthetic-data demo. Not medical advice and not for clinical use."
}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, patient/chunk counts |
| `POST /ingest` | Ingest synthetic notes for a patient (PII redacted first) |
| `POST /ask` | Question → extractive answer + citations + confidence |
| `GET /notes/{patient_id}/summary` | Conditions, exercises, red flags, follow-up |
| `POST /demo/load-sample` | Load the fictional sample patients |

## Design decisions

- **TF-IDF first, embeddings later.** `app/retrieval.py` hides retrieval
  behind `add()`/`search()`. A FAISS + sentence-transformers index with
  the same interface drops in without touching the API. TF-IDF needs no
  model download or API key and its failures are easy to debug (exact
  keyword mismatch) — the right baseline to beat, and to measure against.
- **Extractive answers, optional LLM.** `compose_answer()` quotes the
  most relevant sentences from retrieved chunks. The LLM upgrade is
  marked `TODO` in `app/main.py`: pass chunks as context, require
  citations, validate output against the same Pydantic schema, keep the
  extractive path as the no-key fallback.
- **Redact before storage.** PII never reaches the store or the index,
  so it can't leak back out through a citation snippet.
- **Structured output everywhere.** Every response is a Pydantic model;
  invalid input (bad `patient_id`, `top_k` out of range, tiny notes)
  returns 422, unknown patients return 404.
- **Honest confidence.** `confidence` is a heuristic from the top
  retrieval score, *not* a calibrated probability. The schema says so.

## Limitations (know these cold)

- In-memory store and full TF-IDF refit on every ingest — fine for
  hundreds of chunks, wrong at scale. No persistence, no auth.
- TF-IDF matches keywords, not meaning: "lumbar" won't match "lower
  back" unless both appear. Synonyms/abbreviations are the classic
  clinical-NLP failure mode.
- Redaction is regex + a name list. It misses unlisted names and
  indirect identifiers; it is **not** de-identification or compliance.
- Summary extraction is keyword dictionaries — transparent but brittle
  (negation like "no numbness" still flags `numbness` as a red flag;
  fixing that is a great first improvement).
- No evaluation yet: no labelled question set, so retrieval quality is
  unmeasured. Don't quote accuracy numbers you haven't measured.

## Roadmap

1. **Embeddings + FAISS** index behind the same interface; compare
   against TF-IDF on a small labelled QA set with **Recall@k** / MRR.
2. **Negation-aware extraction** for red flags ("no numbness" ≠ flag),
   then LLM structured extraction validated by the same schema.
3. **LangGraph agent**: route questions (lookup vs summary vs
   follow-up), retrieve, self-check citations before answering.
4. **MongoDB** persistence for notes/chunks (Stance Health uses it),
   plus proper auth and audit logging.
5. **Evaluation harness**: 30–50 synthetic Q/A pairs with expected
   note_ids; track Recall@3 and citation correctness on every change.
6. Voice-note ingestion (speech-to-text → same pipeline) — the
   MySivi/Harito-flavoured extension.

## What you must be able to explain

Before this goes on a résumé, be able to answer these out loud, without
notes:

- [ ] Walk through one request end-to-end: ingest → redact → chunk →
      index → ask → retrieve → cite. Where does each step live in code?
- [ ] How TF-IDF + cosine similarity rank chunks, and why bigrams and
      English stop-words are on.
- [ ] Why chunk by sentences with a size cap, and what breaks if chunks
      are too big or too small.
- [ ] Why redaction happens before storage, and three ways it can fail.
- [ ] Why the answer is extractive, what the LLM version would change,
      and how you'd stop it hallucinating (context-only prompt,
      citations, schema validation, "not enough evidence" path).
- [ ] What `confidence` actually is (heuristic, uncalibrated) and how
      you'd calibrate/evaluate it.
- [ ] How you'd measure retrieval quality (Recall@k on labelled pairs)
      and what you'd expect FAISS/embeddings to improve — and worsen.
- [ ] The negation bug in red-flag extraction, and how you'd fix it.
- [ ] What changes for real clinical data (consent, de-identification,
      access control, audit, regulation) — and why this demo must never
      see any.

## Checklist before claiming it

- [ ] Clone/run it yourself from a clean venv; tests pass.
- [ ] Read every file; rename/rewrite anything you can't explain.
- [ ] Make at least one change that's yours (fix the negation bug, add
      a condition/exercise, add an endpoint, write a new test).
- [ ] Push it to **your own** GitHub with your own commits and this
      README (edited in your words where it's wrong for you).
- [ ] Only then add one honest résumé line, e.g. "Built a FastAPI
      clinical-notes RAG demo (TF-IDF retrieval, cited extractive
      answers, PII redaction, pytest suite) over synthetic data."
      No invented metrics, no "deployed at scale", no real-patient
      claims.
