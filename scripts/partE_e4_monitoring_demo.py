"""Part E Task 4 demonstration: structured logging + monitoring (200 simulated requests).

Uses FastAPI TestClient (context manager) so startup/shutdown run.
Uses an isolated temporary JSONL log file and resets monitoring before the run.
No datasets/model artifacts are modified.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.main as app_main  # noqa: E402
from mlops.monitoring import get_monitor, reset_monitor  # noqa: E402

RAW_FIELDS = [
    "order_id", "customer_id", "restaurant_id", "order_ts", "city", "items",
    "order_value_inr", "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used",
]
TEST_CSV = ROOT / "data" / "test.csv"

SUPPORT_QUESTIONS = [
    "How long does a refund take after cancellation?",
    "What happens if my order is missing an item?",
    "How do I report a late delivery?",
    "Can I change my delivery address after ordering?",
    "What is the policy for damaged food?",
    "How are promo refunds handled?",
    "When is cash on delivery available?",
    "What happens if the rider cannot contact me?",
    "How do I cancel an order before pickup?",
    "Where can I see my refund status?",
]


def row_to_payload(row: pd.Series) -> dict:
    payload = {}
    for key in RAW_FIELDS:
        value = row[key]
        if key in {"order_id", "customer_id", "restaurant_id", "items", "rider_load", "promo_used"}:
            payload[key] = int(value)
        elif key in {"order_value_inr", "distance_km", "prep_time_min"}:
            payload[key] = float(value)
        else:
            payload[key] = str(value)
    return payload


def is_sensitive_log_entry(entry: dict) -> list[str]:
    forbidden_keys = {
        "question", "body", "request", "prompt", "answer_text", "sources_text",
        "name", "address", "phone", "email", "payment", "api_key", "credential",
    }
    problems = []
    for k in forbidden_keys:
        if k in entry:
            problems.append(f"forbidden_key:{k}")
    # prediction for support must not contain policy text fields
    pred = entry.get("prediction")
    if isinstance(pred, dict):
        for k in ["answer", "text", "question", "prompt"]:
            if k in pred:
                problems.append(f"forbidden_prediction_key:{k}")
        # source_doc_ids are allowed; full source text is not
        if "sources" in pred and isinstance(pred["sources"], list):
            for src in pred["sources"]:
                if isinstance(src, dict) and "text" in src:
                    problems.append("prediction_source_text")
    text = json.dumps(entry, ensure_ascii=False).lower()
    # crude PII markers that should never appear in logs
    markers = ["@", "bearer ", "sk-", "authorization"]
    for m in markers:
        if m in text:
            problems.append(f"marker:{m}")
    return problems


def main() -> None:
    df = pd.read_csv(TEST_CSV)
    valid = df[df[RAW_FIELDS].notna().all(axis=1)].copy().reset_index(drop=True)
    if len(valid) < 120:
        raise SystemExit(f"need >=120 valid rows, got {len(valid)}")
    payloads = [row_to_payload(valid.iloc[i]) for i in range(len(valid))]

    # Deterministic 200-request mix: 70 ETA, 80 cancel-risk, 50 support = 200.
    plan: list[tuple[str, dict]] = []
    for i in range(70):
        plan.append(("/predict/eta", payloads[i % len(payloads)]))
    for i in range(80):
        plan.append(("/predict/cancel-risk", payloads[(i + 30) % len(payloads)]))
    for i in range(50):
        plan.append(("/support/ask", {"question": SUPPORT_QUESTIONS[i % len(SUPPORT_QUESTIONS)]}))
    assert len(plan) == 200

    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "predictions.jsonl"
        monitor = reset_monitor(log_path=log_path, clear_log_file=True)

        status_counts: dict[str, int] = {}
        endpoint_counts: dict[str, int] = {}
        failures: list[dict] = []

        with TestClient(app_main.app) as client:
            for endpoint, body in plan:
                resp = client.post(endpoint, json=body)
                status_counts[str(resp.status_code)] = status_counts.get(str(resp.status_code), 0) + 1
                endpoint_counts[endpoint] = endpoint_counts.get(endpoint, 0) + 1
                if resp.status_code != 200:
                    failures.append({"endpoint": endpoint, "status": resp.status_code, "body": resp.text[:300]})

        lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
        entries = []
        bad_json = []
        for i, line in enumerate(lines, start=1):
            try:
                entries.append(json.loads(line))
            except Exception as e:
                bad_json.append({"line": i, "error": str(e)})

        sensitive = []
        for i, entry in enumerate(entries, start=1):
            probs = is_sensitive_log_entry(entry)
            if probs:
                sensitive.append({"line": i, "problems": probs})

        snap = monitor.snapshot()
        # cancellation flag count in log
        cancel_entries = [e for e in entries if e.get("endpoint") == "/predict/cancel-risk"]
        flagged = [e for e in cancel_entries if isinstance(e.get("prediction"), dict) and e["prediction"].get("flag") == 1]

        summary = {
            "total_requests_planned": len(plan),
            "endpoint_plan_counts": {"/predict/eta": 70, "/predict/cancel-risk": 80, "/support/ask": 50},
            "status_counts": status_counts,
            "endpoint_counts": endpoint_counts,
            "failures": failures,
            "monitor_total_prediction_requests": snap["total_prediction_requests"],
            "monitor_total_prediction_errors": snap["total_prediction_errors"],
            "monitor_successful_predictions": snap["successful_predictions"],
            "log_line_count": len(lines),
            "valid_json_line_count": len(entries),
            "invalid_json_line_count": len(bad_json),
            "cancel_risk_prediction_count": len(cancel_entries),
            "cancel_risk_flagged_count": len(flagged),
            "cancel_flagged_last_100_share": snap["cancel_flagged_last_100_share"],
            "latency_count": snap["latency"]["count"],
            "p50_ms": snap["latency"]["p50_ms"],
            "p95_ms": snap["latency"]["p95_ms"],
            "p99_ms": snap["latency"]["p99_ms"],
            "sensitive_issue_count": len(sensitive),
            "sensitive_issues": sensitive[:5],
            "demo_log_path_was_temporary": True,
        }
        print("===E4_MONITORING_DEMO_SUMMARY===")
        print(json.dumps(summary, indent=2))
        print("===E4_SAMPLE_20_JSON_LINES===")
        # 20 sample lines: spread across endpoint types
        sample_indices = list(range(0, 5)) + list(range(70, 75)) + list(range(150, 160))
        for idx in sample_indices[:20]:
            if idx < len(lines):
                print(lines[idx])
        print("===E4_SAMPLE_LINE_COUNT===")
        print(min(20, len(lines)))


if __name__ == "__main__":
    main()
