#!/usr/bin/env python3
"""Adversarial evaluation harness (synthetic cases only).

Runs data/adversarial_cases.json end-to-end through the FastAPI app
(in-process TestClient, fresh in-memory state per case) and reports:

* pass/fail per category: negation, PII obfuscation, cross-patient
  leakage, unanswerable/abstention, code-switched Kannada/Hindi;
* a failure taxonomy (counts by failure type, e.g.
  false_positive_red_flag, pii_leak, cross_patient_leak,
  failure_to_abstain, code_switch_miss);
* latency p50/p95 measured locally per case (ingest + ask/summary,
  in-process -- NOT network latency, NOT a production benchmark).

Usage:
    python scripts/evaluate.py            # human-readable report
    python scripts/evaluate.py --json     # machine-readable report
    python scripts/evaluate.py --output report.json

Exit code 0 iff every case passes. Numbers describe this synthetic
case set only; they are not clinical accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("REDACT_NAMES", "Asha Verma")

from fastapi.testclient import TestClient  # noqa: E402

from app import main as main_module  # noqa: E402

ABSTAIN_PHRASE = "Not enough evidence"


def reset_state() -> None:
    main_module.NOTES.clear()
    main_module.INDEX.clear()


def ingest(client: TestClient, patient_id: str, notes: list[str]) -> None:
    r = client.post("/ingest", json={
        "patient_id": patient_id,
        "notes": [{"note_id": f"{patient_id}-n{i}", "text": t}
                  for i, t in enumerate(notes)],
    })
    assert r.status_code == 200, r.text


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (same method as numpy default)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100) * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def check_summary(case: dict, body: dict) -> list[tuple[str, str]]:
    """Return [(failure_type, detail), ...] for a summary response."""
    failures, expect = [], case.get("expect", {})
    for field, ftype in (("red_flags", "red_flag_misclassification"),
                         ("denied_red_flags", "denied_misclassification"),
                         ("historical_red_flags",
                          "historical_misclassification")):
        key = f"{field}_exact"
        if key in expect and sorted(body[field]) != sorted(expect[key]):
            extra = set(body[field]) - set(expect[key])
            missing = set(expect[key]) - set(body[field])
            if field == "red_flags" and extra:
                failures.append(("false_positive_red_flag",
                                 f"extra {sorted(extra)}"))
            if field == "red_flags" and missing:
                failures.append(("false_negative_red_flag",
                                 f"missing {sorted(missing)}"))
            if field != "red_flags":
                failures.append((ftype, f"{field}={body[field]} "
                                        f"expected {expect[key]}"))
    for field in ("conditions", "exercises"):
        for item in expect.get(f"{field}_contains", []):
            if item not in body[field]:
                ftype = ("code_switch_miss" if case["category"] == "code_switch"
                         else "extraction_miss")
                failures.append((ftype, f"{item!r} not in {field} "
                                        f"{body[field]}"))
        for item in expect.get(f"{field}_absent", []):
            if item in body[field]:
                failures.append(("extraction_false_positive",
                                 f"{item!r} unexpectedly in {field}"))
    return failures


def check_ask(case: dict, body: dict) -> list[tuple[str, str]]:
    failures, expect = [], case.get("expect", {})
    blob = json.dumps(body)
    for needle in expect.get("must_not_contain", []):
        if needle.lower() in blob.lower():
            ftype = {"pii_obfuscation": "pii_leak",
                     "cross_patient_leakage": "cross_patient_leak"}.get(
                         case["category"], "unexpected_content")
            failures.append((ftype, f"response contains {needle!r}"))
    for needle in expect.get("must_contain", []):
        if needle.lower() not in blob.lower():
            ftype = ("code_switch_miss" if case["category"] == "code_switch"
                     else "retrieval_miss")
            failures.append((ftype, f"response missing {needle!r}"))
    for needle in expect.get("expansions_contain", []):
        if needle not in body.get("query_expansions", []):
            failures.append(("code_switch_miss",
                             f"query_expansions={body.get('query_expansions')} "
                             f"missing {needle!r}"))
    if expect.get("abstain"):
        if ABSTAIN_PHRASE not in body["answer"] or body["citations"]:
            failures.append(("failure_to_abstain",
                             f"answer={body['answer']!r} "
                             f"citations={len(body['citations'])}"))
        if body["confidence"] != 0.0:
            failures.append(("failure_to_abstain",
                             f"confidence={body['confidence']} != 0"))
    only_from = expect.get("citations_only_from")
    if only_from:
        bad = [c["patient_id"] for c in body["citations"]
               if c["patient_id"] != only_from]
        if bad:
            failures.append(("cross_patient_leak",
                             f"citations from {bad}, expected only "
                             f"{only_from}"))
    return failures


def run_case(client: TestClient, case: dict) -> list[tuple[str, str]]:
    reset_state()
    kind = case["kind"]
    if kind == "summary":
        ingest(client, "eval-patient", case["notes"])
        r = client.get("/notes/eval-patient/summary")
        assert r.status_code == 200, r.text
        return check_summary(case, r.json())
    if kind == "ask":
        ingest(client, "eval-patient", case["notes"])
        r = client.post("/ask", json={"patient_id": "eval-patient",
                                      "question": case["question"]})
        assert r.status_code == 200, r.text
        return check_ask(case, r.json())
    if kind == "cross_patient":
        for pid, notes in case["patients"].items():
            ingest(client, pid, notes)
        r = client.post("/ask", json={"patient_id": case["ask_patient"],
                                      "question": case["question"]})
        assert r.status_code == 200, r.text
        failures = check_ask(case, r.json())
        expect = case.get("expect", {})
        if expect.get("summary_patient"):
            s = client.get(
                f"/notes/{expect['summary_patient']}/summary").json()
            for item in expect.get("summary_conditions_absent", []):
                if item in s["conditions"]:
                    failures.append(("cross_patient_leak",
                                     f"summary conditions contain {item!r}"))
            for item in expect.get("summary_red_flags_absent", []):
                if item in s["red_flags"]:
                    failures.append(("cross_patient_leak",
                                     f"summary red_flags contain {item!r}"))
        return failures
    raise ValueError(f"unknown case kind: {kind}")


def evaluate(cases: list[dict]) -> dict:
    client = TestClient(main_module.app)
    results = []
    for case in cases:
        start = time.perf_counter()
        failures = run_case(client, case)
        latency_ms = (time.perf_counter() - start) * 1000
        results.append({
            "id": case["id"],
            "category": case["category"],
            "passed": not failures,
            "failures": [{"type": t, "detail": d} for t, d in failures],
            "latency_ms": round(latency_ms, 2),
        })
    by_category: dict[str, dict] = {}
    for r in results:
        bucket = by_category.setdefault(
            r["category"], {"total": 0, "passed": 0, "latencies_ms": []})
        bucket["total"] += 1
        bucket["passed"] += int(r["passed"])
        bucket["latencies_ms"].append(r["latency_ms"])
    for bucket in by_category.values():
        lat = bucket.pop("latencies_ms")
        bucket["latency_p50_ms"] = round(percentile(lat, 50), 2)
        bucket["latency_p95_ms"] = round(percentile(lat, 95), 2)
    all_lat = [r["latency_ms"] for r in results]
    taxonomy = Counter(f["type"] for r in results for f in r["failures"])
    return {
        "disclaimer": ("Synthetic adversarial cases only; not clinical "
                       "accuracy. Latency is in-process (TestClient), "
                       "ingest+query per case, local machine."),
        "total": len(results),
        "passed": sum(r["passed"] for r in results),
        "failed": sum(not r["passed"] for r in results),
        "by_category": by_category,
        "failure_taxonomy": dict(sorted(taxonomy.items())),
        "latency_ms": {
            "p50": round(percentile(all_lat, 50), 2),
            "p95": round(percentile(all_lat, 95), 2),
            "mean": round(statistics.fmean(all_lat), 2),
            "max": round(max(all_lat), 2),
        },
        "results": results,
    }


def print_report(report: dict) -> None:
    print(report["disclaimer"])
    print(f"\n{report['passed']}/{report['total']} cases passed "
          f"({report['failed']} failed)\n")
    print(f"{'category':<26} {'pass':<8} {'p50 ms':<9} {'p95 ms':<9}")
    for cat, b in sorted(report["by_category"].items()):
        print(f"{cat:<26} {b['passed']}/{b['total']:<6} "
              f"{b['latency_p50_ms']:<9} {b['latency_p95_ms']:<9}")
    lat = report["latency_ms"]
    print(f"\noverall latency ms: p50={lat['p50']} p95={lat['p95']} "
          f"mean={lat['mean']} max={lat['max']}")
    print("\nfailure taxonomy:")
    if report["failure_taxonomy"]:
        for ftype, count in report["failure_taxonomy"].items():
            print(f"  {ftype}: {count}")
    else:
        print("  (no failures)")
    for r in report["results"]:
        if not r["passed"]:
            print(f"\nFAIL {r['id']} [{r['category']}]")
            for f in r["failures"]:
                print(f"  {f['type']}: {f['detail']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(
        ROOT / "data" / "adversarial_cases.json"))
    parser.add_argument("--json", action="store_true",
                        help="print JSON instead of the text report")
    parser.add_argument("--output", help="also write JSON report here")
    args = parser.parse_args()

    payload = json.loads(Path(args.cases).read_text())
    report = evaluate(payload["cases"])
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
