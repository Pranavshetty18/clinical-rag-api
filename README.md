# Clinical RAG API (synthetic demo)

A small, runnable retrieval-augmented QA service over **fictional**
physiotherapy/clinical notes: ingest notes, ask questions, get extractive
answers **with citations**, and pull a structured per-patient summary.

> ⚠️ **Synthetic data only. Not medical advice, not for clinical use.**
> Every patient in `data/sample_notes.json` and every case in
> `data/adversarial_cases.json` is invented. Never put real patient
> data into this demo.

Built as a learning project for healthcare-AI / ML internship
applications. It runs with **no external API key and no LLM**: retrieval
is TF-IDF and answers are composed extractively from retrieved chunks.
The interesting parts are not the RAG plumbing — they are the clinical
failure modes a generic RAG clone ignores, each with an adversarial
test that tries to break it.

## What's different from a generic RAG clone

| Generic RAG clone | This project |
|---|---|
| Keyword/LLM summary flags every symptom it sees | **Negation-scope-aware extraction**: "no numbness or tingling" → `denied_red_flags`, "no numbness but weakness" → weakness still flagged, "night pain resolved" → `historical_red_flags`. Latest mention across visits wins. |
| English-only; romanised Kannada/Hindi is out-of-vocabulary noise | **Transparent code-switch lexicon** (31 hand-written entries, 13 Kannada + 18 Hindi): `bennu novu`/`benno novu` → lower back pain, `kamar dard` → lower back pain, `jwara illa` → fever *denied* (negator preserved). Expansions are returned in the response (`query_expansions`), not silently applied. It is a table you can audit, **not a language model**. |
| Answers something for every question | **Abstention**: TF-IDF score threshold *plus* a lexical content-overlap gate, so "What insulin dosage was prescribed?" abstains instead of matching a back-pain note on the word "prescribed". |
| Redacts plain `name@email.com` / `9876543210` if at all | **Obfuscation-aware redaction before storage**: spaced digits (`9 8 7 6 …`), digit words (`nine eight seven …`), grouped/`(+91)` numbers, spelled-out emails (`asha dot verma at example dot com`, `asha[at]example[dot]com`). Only variants the eval proves are claimed. |
| "Accuracy: 95%" (unmeasured) | **Adversarial eval harness** (`scripts/evaluate.py`, 50 synthetic cases) with a failure taxonomy and measured local latency. Numbers below are from actually running it, with their caveats. |
| Cross-patient leakage untested | Patient-scoped retrieval + leakage probes: asking patient A about patient B's condition/unique terms/PII must return nothing of B's. |

## Architecture

```mermaid
flowchart TD
    subgraph Ingest["POST /ingest"]
        A[Synthetic note] --> B[Redact PII<br/>plain + obfuscated]
        B --> C[Chunk by sentence]
        C --> D[Lexicon-expand index text<br/>bennu novu → lower back pain]
        D --> E[(In-memory store<br/>patient_id → notes)]
        D --> F[(TF-IDF index<br/>sklearn, cosine)]
    end
    subgraph Ask["POST /ask"]
        G[Question] --> H[Code-switch query expansion<br/>reported in response]
        H --> I[Patient-scoped TF-IDF search]
        F --> I
        I --> J{Score ≥ 0.05 AND<br/>content-word overlap?}
        J -- no --> K[Abstain:<br/>not enough evidence]
        J -- yes --> L[Extractive answer<br/>+ citations quoting original text]
    end
    subgraph Summary["GET /notes/{id}/summary"]
        E --> M[Lexicon normalise in place<br/>jwara illa → fever illa]
        M --> N[Negation-scope classifier<br/>affirmed / denied / historical]
        N --> O[conditions, exercises, red_flags,<br/>denied_red_flags, historical_red_flags]
    end
```

| File | What it does |
|---|---|
| `app/main.py` | FastAPI app, extractive answers, abstention gate |
| `app/schemas.py` | Pydantic request/response models + validation |
| `app/redaction.py` | Email/phone redaction incl. obfuscations, before storage |
| `app/retrieval.py` | Sentence chunking + TF-IDF index (`add`/`search`/`clear`) |
| `app/summary.py` | Negation-scope-aware structured extraction |
| `app/lexicon.py` | Romanised Kannada/Hindi symptom lexicon (auditable table) |
| `data/sample_notes.json` | 3 fictional patients, 5 notes |
| `data/adversarial_cases.json` | 50 synthetic adversarial eval cases |
| `scripts/evaluate.py` | Eval harness: per-category pass, failure taxonomy, latency |
| `tests/` | pytest: API, negation, redaction, code-switch, eval harness |

## Run it locally

```bash
cd clinical-rag-api
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + pytest/httpx
python -m pytest -q                   # 48 tests
python scripts/evaluate.py            # adversarial eval (50 cases)
uvicorn app.main:app --reload         # http://127.0.0.1:8000/docs
```

Optional: `REDACT_NAMES="Jane Doe,John Smith" uvicorn app.main:app`
adds names to the redaction list (emails and phone numbers are always
redacted).

Docker (API only; the eval harness needs the dev dependencies):

```bash
docker build -t clinical-rag-api .
docker run -p 8000:8000 clinical-rag-api
```

## Example calls

```bash
curl -X POST http://127.0.0.1:8000/demo/load-sample
curl http://127.0.0.1:8000/notes/patient-001/summary
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"patient_id":"patient-001","question":"bennu novu ge exercises enu?"}'
curl http://127.0.0.1:8000/health
```

Actual summary output for sample patient-001 (note the denied flags —
the notes say "No numbness or tingling" and "No radiating pain"):

```json
{
  "patient_id": "patient-001",
  "note_count": 2,
  "conditions": ["lower back pain", "posture"],
  "exercises": ["bird dog", "dead bug", "glute bridge", "cat-cow"],
  "red_flags": [],
  "denied_red_flags": ["numbness", "tingling", "radiating pain"],
  "historical_red_flags": [],
  "follow_up": ["Follow up in three weeks to reassess core endurance and decide on return to recreational running."],
  "disclaimer": "Synthetic-data demo. Not medical advice and not for clinical use."
}
```

The Kannada question above returns the bird-dog/glute-bridge answer
with citations and `"query_expansions": ["bennu novu (kannada) ->
lower back pain"]` — the expansion is shown, not hidden.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, patient/chunk counts |
| `POST /ingest` | Ingest synthetic notes (PII redacted first) |
| `POST /ask` | Question → extractive answer + citations + confidence + `query_expansions`, or abstention |
| `GET /notes/{patient_id}/summary` | Conditions, exercises, affirmed/denied/historical red flags, follow-up |
| `POST /demo/load-sample` | Load the fictional sample patients |

`denied_red_flags`, `historical_red_flags` and `query_expansions` are
additive fields; older clients ignoring them keep working.

## Evaluation (honest, synthetic, measured)

`python scripts/evaluate.py` runs 50 hand-written synthetic cases
end-to-end (fresh in-memory state per case) and reports pass/fail per
category, a failure taxonomy, and per-case latency. Measured locally
on 2026-12-26 (in-process TestClient, ingest + query per case — **not**
network or production latency):

| Category | Cases | Passed | p50 ms | p95 ms |
|---|---:|---:|---:|---:|
| negation | 16 | 16 | 5.96 | 13.37 |
| code_switch | 12 | 12 | 5.82 | 6.87 |
| pii_obfuscation | 10 | 10 | 6.77 | 10.12 |
| cross_patient_leakage | 6 | 6 | 11.28 | 12.87 |
| unanswerable_abstention | 6 | 6 | 6.44 | 6.79 |
| **total** | **50** | **50** | **6.39** | **12.45** |

Across three repeat runs overall p50 was 6.0–6.1 ms and p95
11.4–11.9 ms; the table is one representative run. Failure taxonomy
for that run: no failures. The taxonomy counts, when they occur:
`false_positive_red_flag`, `false_negative_red_flag`,
`denied_misclassification`, `historical_misclassification`,
`pii_leak`, `cross_patient_leak`, `failure_to_abstain`,
`code_switch_miss`, `retrieval_miss`, `extraction_miss`,
`extraction_false_positive`. Exit code is non-zero if any case fails,
and the same harness runs inside pytest.

**Read these numbers correctly:** 50/50 on cases written alongside the
implementation proves the code does what its author intended on those
inputs — it is a regression suite, not clinical accuracy and not
generalisation. The honest next step is held-out cases written by
someone else (or generated from templates the implementation wasn't
tuned on), where the score will drop and the taxonomy will earn its
keep. During development the harness did catch two real bugs that
unit tests hadn't: generic-word overlap defeating abstention
(abs-01) and Hindi `lekin` ("but") not cutting negation scope
(cs-12); both were fixed in the app, not by editing the cases.

## Design decisions — why this, why not the alternative

- **Negation rules, not an LLM extractor.** Why: deterministic,
  auditable ("why was weakness flagged?" has a token-level answer),
  free, offline, and testable case-by-case. Why not LLM: better
  coverage of unseen phrasing, but non-deterministic, needs a key,
  and its errors are harder to enumerate. The rule engine's scope
  model (denial lists, contrast cut-offs, affirming-verb cut-offs,
  post-posed markers, latest-mention-wins) is the baseline an LLM
  extractor would have to beat on this same eval set.
- **Lexicon, not translation/multilingual embeddings.** Why: 31
  entries a reviewer can read in one sitting; zero model download;
  expansions are surfaced in the API response. Why not embeddings:
  they'd handle unseen spellings and native script, but silently —
  and a wrong silent mapping in a clinical summary is worse than an
  honest miss. Romanisation has no standard spelling, so variants
  (`bennu`/`benno`, `jhanjhanahat`/`jhunjhunahat`) are explicit data.
- **TF-IDF first, embeddings later.** `app/retrieval.py` hides
  retrieval behind `add()`/`search()`. TF-IDF failures are debuggable
  (exact keyword mismatch) and it needs no key. Its known weakness —
  synonyms ("lumbar" ≠ "lower back") — is partly patched by the
  lexicon and otherwise fails honestly via abstention.
- **Extractive answers, not generative.** Answers quote retrieved
  sentences, so every claim is checkable against its citation and
  nothing can be hallucinated into existence. The cost is fluency
  and synthesis across notes. An LLM version must keep citations,
  schema validation and the abstention path.
- **Abstention gate with a lexical check, not score alone.** A cosine
  threshold is fooled by generic words ("prescribed"). Requiring a
  non-generic query term in a retrieved chunk trades recall
  (synonym-only questions abstain) for not answering irrelevantly —
  the right trade in a clinical-adjacent demo.
- **Latest mention wins, not union across visits.** Union would keep
  patient-002's resolved night pain flagged forever, training users
  to ignore flags. Cost: ingest order is assumed chronological; a
  late-arriving old note would wrongly override a newer one.
- **Redact before storage, not at output.** PII that never reaches
  the store/index cannot leak through a citation snippet, a summary,
  or a future endpoint someone forgets to filter.
- **Honest confidence.** `confidence` is a heuristic from the top
  retrieval score, *not* a calibrated probability. The schema says so.

## Limitations (know these cold)

- **Synthetic everything.** No real notes, no clinician review, no
  clinical validity. The lexicon is a small hand-written table:
  romanised spellings vary, native Kannada/Devanagari script is not
  handled, and entries can be ambiguous (`oota` is both ಊತ "swelling"
  and, with a retroflex, ಊಟ "a meal" — the distinction is lost in
  romanisation).
- **Negation scope is a token window, not a parse tree.** It handles
  denial lists, contrast, post-posed and historical markers, but not
  family history ("mother has fever" would flag fever), hypotheticals
  ("return if fever develops"), sarcasm, or symptoms outside the
  dictionaries. Conditions/exercises use the same classifier, so
  their errors mirror red-flag errors.
- **Redaction is regex + a name list.** It covers the obfuscations in
  the eval (spaced/digit-word/grouped phones, spelled-out emails with
  a common-TLD allow-list) and no more: unlisted names, novel
  obfuscations, and indirect identifiers pass through. It is **not**
  de-identification or compliance.
- **Retrieval is lexical.** Synonyms/abbreviations without a lexicon
  entry miss; the abstention gate then (correctly but unhelpfully)
  refuses. No Recall@k/MRR on a labelled QA set yet — the adversarial
  set measures failure modes, not ranking quality.
- **In-memory, single-process.** Full TF-IDF refit per ingest; no
  persistence, auth, audit log, or concurrency story. Fine for
  hundreds of chunks, wrong at scale.
- **Eval cases were authored with the implementation** (see above).
  Treat 50/50 as "no known regressions", never as accuracy.

## Roadmap

1. Held-out adversarial cases (written blind / template-generated);
   publish the taxonomy counts even when they hurt.
2. Embeddings + FAISS behind the same interface; compare against
   TF-IDF + lexicon on the eval set and a labelled QA set
   (Recall@k / MRR) before adopting.
3. Native-script Kannada/Hindi input and a larger, clinician-checked
   lexicon — or a multilingual embedding model measured against the
   lexicon baseline.
4. LLM structured extraction validated by the same schema, gated by
   the negation eval; extractive path stays as fallback.
5. Persistence (Postgres/MongoDB), auth, audit logging — prerequisites
   before anything resembling real data, plus proper de-identification
   review.

## Interview talking points

Be able to answer these out loud, without notes:

- [ ] Walk through one request end-to-end: ingest → redact → chunk →
      lexicon-expand → index → ask → expand → retrieve → abstain or
      cite. Where does each step live in code?
- [ ] "No numbness or tingling" vs "no numbness but weakness" vs
      "no numbness, reports weakness": how does scope extend across
      the list but stop at "but"/"reports"? What breaks first?
- [ ] Why latest-mention-wins for resolved symptoms, and when is it
      wrong? (Out-of-order notes.)
- [ ] Why a 31-entry lexicon instead of a translation API or
      multilingual embeddings? What does transparency buy, what does
      it cost? Why is `jwara illa` denied rather than flagged?
- [ ] The abstention bug the eval caught: why did a cosine threshold
      answer an insulin question from a back-pain note, and what does
      the content-overlap gate sacrifice?
- [ ] Three ways redaction can still fail; why redact before storage
      rather than filtering responses?
- [ ] Why is 50/50 not an accuracy claim? How would you build a
      held-out set, and what failure types do you expect to appear?
- [ ] What `confidence` actually is (heuristic, uncalibrated) and how
      you'd calibrate/evaluate it.
- [ ] What changes for real clinical data (consent,
      de-identification, access control, audit, regulation) — and why
      this demo must never see any.

## Checklist before claiming it

- [ ] Clone/run it yourself from a clean venv; tests and eval pass.
- [ ] Read every file; rename/rewrite anything you can't explain.
- [ ] Add at least one adversarial case of your own that initially
      fails, then fix the code (not the case).
- [ ] Push it to **your own** GitHub with your own commits and this
      README (edited in your words where it's wrong for you).
- [ ] Only then add one honest résumé line, e.g. "Built a FastAPI
      clinical-notes RAG demo over synthetic data (TF-IDF retrieval,
      cited extractive answers, negation-aware red-flag extraction,
      romanised Kannada/Hindi lexicon, obfuscation-aware PII
      redaction, 50-case adversarial eval harness)." No invented
      metrics, no "deployed at scale", no real-patient claims.
