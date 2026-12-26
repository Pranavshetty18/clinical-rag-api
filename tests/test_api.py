"""API tests. Run: python -m pytest -q

State is in-memory and shared, so each test uses its own patient_id.
"""
import os

os.environ["REDACT_NAMES"] = "Asha Verma"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)

NOTE = {
    "note_id": "t1-visit-1",
    "author_role": "physiotherapist",
    "text": ("Patient has lower back pain with no numbness. Prescribed "
             "bird dog and glute bridge exercises daily. "
             "Follow up in two weeks to reassess progress."),
}


def ingest(patient_id: str, text: str = NOTE["text"]) -> None:
    r = client.post("/ingest", json={
        "patient_id": patient_id,
        "notes": [{**NOTE, "text": text}],
    })
    assert r.status_code == 200, r.text


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_then_ask_returns_citation():
    ingest("test-ask")
    r = client.post("/ask", json={
        "patient_id": "test-ask",
        "question": "What exercises were prescribed for lower back pain?",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["citations"], "expected at least one citation"
    assert body["citations"][0]["note_id"] == "t1-visit-1"
    assert "bird dog" in body["answer"].lower()
    assert 0 < body["confidence"] <= 0.95
    assert "Not medical advice" in body["disclaimer"]


def test_pii_is_redacted_before_storage():
    ingest("test-pii", text=(
        "Asha Verma can be reached at asha.verma@example.com or "
        "+91 98765 43210 about her knee osteoarthritis and squat "
        "programme. Asha reports swelling after long walks."))
    r = client.post("/ask", json={
        "patient_id": "test-pii",
        "question": "knee osteoarthritis squat swelling contact",
    })
    assert r.status_code == 200, r.text
    blob = r.text
    assert "asha.verma@example.com" not in blob
    assert "98765" not in blob
    assert "Asha" not in blob and "Verma" not in blob
    assert "[REDACTED_EMAIL]" in blob
    assert "[REDACTED_PHONE]" in blob
    assert "[REDACTED_NAME]" in blob


def test_summary_structure():
    ingest("test-summary")
    r = client.get("/notes/test-summary/summary")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["patient_id"] == "test-summary"
    assert body["note_count"] == 1
    assert "lower back pain" in body["conditions"]
    assert "bird dog" in body["exercises"]
    # The note says "no numbness": it must be denied, NOT flagged.
    # (This assertion previously expected the negation bug.)
    assert "numbness" not in body["red_flags"]
    assert "numbness" in body["denied_red_flags"]
    assert any("two weeks" in f for f in body["follow_up"])


def test_unknown_patient_is_404():
    assert client.get("/notes/nope-404/summary").status_code == 404
    r = client.post("/ask", json={"patient_id": "nope-404",
                                  "question": "anything at all?"})
    assert r.status_code == 404


def test_validation_rejects_bad_input():
    # top_k out of range, and a too-short note text
    assert client.post("/ask", json={"question": "pain?",
                                     "top_k": 99}).status_code == 422
    r = client.post("/ingest", json={
        "patient_id": "bad id!",
        "notes": [{"text": "short"}],
    })
    assert r.status_code == 422


def test_demo_sample_loads_and_answers():
    r = client.post("/demo/load-sample")
    assert r.status_code == 200, r.text
    assert sum(p["notes_ingested"] for p in r.json()) == 5
    r = client.get("/notes/patient-002/summary")
    assert "shoulder impingement" in r.json()["conditions"]
    # Sample patient-001 denies numbness/tingling/radiating pain, and
    # patient-002's night pain resolved by visit 2.
    s1 = client.get("/notes/patient-001/summary").json()
    assert s1["red_flags"] == []
    assert set(s1["denied_red_flags"]) == {
        "numbness", "tingling", "radiating pain"}
    s2 = r.json()
    assert "night pain" not in s2["red_flags"]
    assert "night pain" in s2["historical_red_flags"]
