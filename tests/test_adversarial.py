"""Negation scope, PII obfuscation, code-switching, abstention, eval.

The full adversarial set lives in data/adversarial_cases.json and is run
by scripts/evaluate.py; test_eval_harness_all_cases_pass runs it here too
so a regression fails pytest, not just the script.
"""
import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.lexicon import LEXICON, expand_in_place, expand_query
from app.main import app
from app.redaction import redact
from app.summary import CONDITIONS, RED_FLAG_PHRASES, summarise

client = TestClient(app)
ROOT = Path(__file__).resolve().parent.parent


# --- negation scope ---------------------------------------------------------
@pytest.mark.parametrize("notes,red,denied,historical", [
    (["No numbness or tingling in the legs."], [],
     ["numbness", "tingling"], []),
    (["No numbness but weakness in the left leg."], ["weakness"],
     ["numbness"], []),
    (["Denies fever, swelling and weakness. Reports tingling."],
     ["tingling"], ["weakness", "fever", "swelling"], []),
    (["No numbness, reports weakness."], ["weakness"], ["numbness"], []),
    (["Night pain present.", "Night pain resolved."], [], [],
     ["night pain"]),
    (["History of fever last month. Now reports weakness."],
     ["weakness"], [], ["fever"]),
    (["No change in numbness since last visit."], ["numbness"], [], []),
    (["Not only numbness but also weakness."],
     ["numbness", "weakness"], [], []),
    (["Numbness absent. Fever: none."], [], ["numbness", "fever"], []),
    (["Weakness without numbness."], ["weakness"], ["numbness"], []),
    (["Neither numbness nor tingling."], [],
     ["numbness", "tingling"], []),
    (["No longer has tingling, but weakness persists."], ["weakness"],
     [], ["tingling"]),
    (["No numbness at first visit.", "Now reports numbness."],
     ["numbness"], [], []),
    (["Patient is not without numbness."], ["numbness"], [], []),
    (["Does not report weakness."], [], ["weakness"], []),
    (["Tingling denied, weakness noted."], ["weakness"], ["tingling"], []),
    (["Reports numbness since yesterday."], ["numbness"], [], []),
])
def test_negation_scope(notes, red, denied, historical):
    body = summarise(notes)
    assert sorted(body["red_flags"]) == sorted(red)
    assert sorted(body["denied_red_flags"]) == sorted(denied)
    assert sorted(body["historical_red_flags"]) == sorted(historical)


def test_negated_condition_and_exercise_excluded():
    body = summarise(["No lower back pain now. Avoid squats, continue "
                      "plank and bird dog."])
    assert "lower back pain" not in body["conditions"]
    assert "squat" not in body["exercises"]
    assert {"bird dog", "plank"} <= set(body["exercises"])


# --- PII obfuscation --------------------------------------------------------
@pytest.mark.parametrize("text,secret,marker", [
    ("call 9 8 7 6 5 4 3 2 1 0 today", "9 8 7 6", "[REDACTED_PHONE]"),
    ("call 98 765 43210 today", "43210", "[REDACTED_PHONE]"),
    ("call (+91) 98765-43210 today", "98765", "[REDACTED_PHONE]"),
    ("call 91 98765 43210 today", "98765", "[REDACTED_PHONE]"),
    ("call 09876543210 today", "9876543210", "[REDACTED_PHONE]"),
    ("number nine eight seven six five four three two one zero ok",
     "nine eight seven", "[REDACTED_PHONE]"),
    ("mail asha dot verma at example dot com please",
     "asha dot verma", "[REDACTED_EMAIL]"),
    ("mail asha[at]example[dot]com please", "asha[at]",
     "[REDACTED_EMAIL]"),
    ("mail asha (at) example (dot) com please", "asha (at)",
     "[REDACTED_EMAIL]"),
    ("mail asha @ example . com please", "asha @ example",
     "[REDACTED_EMAIL]"),
])
def test_pii_obfuscation_redacted(text, secret, marker):
    out = redact(text, names=[])
    assert secret not in out
    assert marker in out


def test_redaction_no_false_positive_on_reps_dates_prose():
    text = ("Bird dog 3 sets of 10 reps, review on 2026-11-03. "
            "Pain at night, review at home. Come back soon.")
    assert redact(text, names=[]) == text


# --- code-switch lexicon ----------------------------------------------------
def test_lexicon_canonical_targets_exist():
    known = set(CONDITIONS) | set(RED_FLAG_PHRASES)
    for entry in LEXICON:
        assert entry.canonical in known, entry
        assert entry.language in {"kannada", "hindi"}


def test_expand_in_place_preserves_negator():
    expanded, matched = expand_in_place("bennu novu ide, jwara illa")
    assert expanded == "lower back pain ide, fever illa"
    assert {m.language for m in matched} == {"kannada"}


def test_expand_query_is_transparent():
    expanded, notes = expand_query("kamar dard ke liye exercises?")
    assert "lower back pain" in expanded
    assert notes == ["kamar dard (hindi) -> lower back pain"]
    assert expand_query("lower back pain exercises?")[1] == []


@pytest.mark.parametrize("note,condition,red,denied", [
    ("Bennu novu ide, jwara illa.", "lower back pain", [], ["fever"]),
    ("Kamar dard hai, pair sunn nahi hai, jhanjhanahat hai.",
     "lower back pain", ["tingling"], ["numbness"]),
    ("Ghutne ka dard hai aur kamzori bhi hai.", "knee pain",
     ["weakness"], []),
    ("Mandi novu ide, prescribed step-ups.", "knee pain", [], []),
])
def test_codeswitch_summary(note, condition, red, denied):
    body = summarise([note])
    assert condition in body["conditions"]
    assert sorted(body["red_flags"]) == sorted(red)
    assert sorted(body["denied_red_flags"]) == sorted(denied)


def _ingest(patient_id, text):
    r = client.post("/ingest", json={
        "patient_id": patient_id,
        "notes": [{"note_id": f"{patient_id}-n1", "text": text}]})
    assert r.status_code == 200, r.text


def test_codeswitch_question_finds_english_note():
    _ingest("adv-cs-q", "Fictional patient with lower back pain. "
                        "Prescribed bird dog exercises daily.")
    r = client.post("/ask", json={"patient_id": "adv-cs-q",
                                  "question": "bennu novu ge exercises enu?"})
    body = r.json()
    assert "bird dog" in body["answer"].lower()
    assert body["query_expansions"] == [
        "bennu novu (kannada) -> lower back pain"]


def test_english_question_finds_romanised_note():
    _ingest("adv-cs-n", "Patient reports ghutne ka dard. Prescribed "
                        "squat and step-ups daily.")
    r = client.post("/ask", json={
        "patient_id": "adv-cs-n",
        "question": "What exercises for knee pain?"})
    body = r.json()
    assert body["citations"], body
    # Citation quotes the original romanised text, not the expansion.
    assert "ghutne ka dard" in body["citations"][0]["snippet"]


# --- abstention + cross-patient isolation -----------------------------------
def test_unanswerable_question_abstains_despite_generic_overlap():
    _ingest("adv-abs", "Fictional patient with lower back pain. "
                       "Prescribed bird dog exercises daily.")
    r = client.post("/ask", json={
        "patient_id": "adv-abs",
        "question": "What insulin dosage was prescribed for diabetes?"})
    body = r.json()
    assert "Not enough evidence" in body["answer"]
    assert body["citations"] == []
    assert body["confidence"] == 0.0


def test_cross_patient_citations_never_leak():
    _ingest("adv-leak-a", "Fictional patient A with neck pain. "
                          "Prescribed chin tucks daily.")
    _ingest("adv-leak-b", "Fictional patient B with frozen shoulder. "
                          "Prescribed pendulum exercises daily.")
    r = client.post("/ask", json={
        "patient_id": "adv-leak-a",
        "question": "frozen shoulder pendulum exercises"})
    body = r.json()
    assert all(c["patient_id"] == "adv-leak-a"
               for c in body["citations"])
    assert "frozen shoulder" not in json.dumps(body).lower()


# --- eval harness -------------------------------------------------------------
def test_eval_harness_all_cases_pass():
    spec = importlib.util.spec_from_file_location(
        "evaluate", ROOT / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = json.loads(
        (ROOT / "data" / "adversarial_cases.json").read_text())["cases"]
    report = module.evaluate(cases)
    assert report["total"] == 50
    assert report["failed"] == 0, report["failure_taxonomy"]
    assert set(report["by_category"]) == {
        "negation", "pii_obfuscation", "cross_patient_leakage",
        "unanswerable_abstention", "code_switch"}
    assert report["latency_ms"]["p95"] >= report["latency_ms"]["p50"] > 0
