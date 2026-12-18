"""Focused tests for Part E Task 4 structured logging and monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as app_main
from mlops.monitoring import PredictionMonitor, get_monitor, percentile, reset_monitor


RAW_PAYLOAD = {
    "order_id": 100376,
    "customer_id": 1988,
    "restaurant_id": 740022,
    "order_ts": "2026-02-22 14:56:00",
    "city": "Bengaluru",
    "items": 2,
    "order_value_inr": 638.0,
    "distance_km": 3.63,
    "prep_time_min": 15.9,
    "rider_load": 1,
    "weather": "rain",
    "payment_mode": "upi",
    "promo_used": 0,
}


@pytest.fixture()
def temp_monitor(tmp_path: Path):
    monitor = get_monitor()
    old_path = monitor.log_path
    reset_monitor(log_path=tmp_path / "predictions.jsonl", clear_log_file=False)
    yield monitor
    # restore default path and clear in-memory state to avoid cross-test pollution
    reset_monitor(log_path=old_path, clear_log_file=False)


@pytest.fixture(scope="module")
def client():
    with TestClient(app_main.app) as c:
        yield c


def _read_log_entries(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def test_percentile_empty_and_basic():
    assert percentile([], 50) is None
    assert percentile([10.0], 95) == 10.0
    vals = [10.0, 20.0, 30.0, 40.0]
    assert percentile(vals, 50) == 25.0
    assert percentile(vals, 95) == 38.5
    assert percentile(vals, 99) == pytest.approx(39.7)


def test_monitor_counters_gauge_latency_and_reset(tmp_path: Path):
    m = PredictionMonitor(log_path=tmp_path / "p.jsonl")
    m.record_request_start()
    m.record_success(endpoint="/predict/eta", model_version="v1", prediction={"eta_minutes": 1.0}, confidence=None, latency_ms=10.0)
    m.record_request_start()
    m.record_error()
    m.record_request_start()
    m.record_success(endpoint="/predict/cancel-risk", model_version="v2", prediction={"cancel_probability": 0.2, "flag": 0}, confidence=0.2, latency_ms=20.0, cancel_flag=0)
    snap = m.snapshot()
    assert snap["total_prediction_requests"] == 3
    assert snap["total_prediction_errors"] == 1
    assert snap["successful_predictions"] == 2
    assert snap["latency"]["count"] == 2
    assert snap["latency"]["p50_ms"] == 15.0
    assert snap["cancel_flagged_last_100_share"] == 0.0
    m.reset()
    snap2 = m.snapshot()
    assert snap2["total_prediction_requests"] == 0
    assert snap2["total_prediction_errors"] == 0
    assert snap2["successful_predictions"] == 0
    assert snap2["latency"]["count"] == 0


def test_cancel_gauge_rolling_window_last_100(tmp_path: Path):
    m = PredictionMonitor(log_path=tmp_path / "p.jsonl", cancel_window=100)
    # fewer than 100
    for flag in [1, 0, 1]:
        m.record_request_start()
        m.record_success(endpoint="/predict/cancel-risk", model_version="v", prediction={"flag": flag}, confidence=0.5, latency_ms=1.0, cancel_flag=flag)
    assert m.cancel_flagged_share_last_100() == pytest.approx(2 / 3)
    # exactly 100: 30 flagged
    m2 = PredictionMonitor(log_path=tmp_path / "p2.jsonl", cancel_window=100)
    for i in range(100):
        flag = 1 if i < 30 else 0
        m2.record_request_start()
        m2.record_success(endpoint="/predict/cancel-risk", model_version="v", prediction={"flag": flag}, confidence=0.5, latency_ms=1.0, cancel_flag=flag)
    assert m2.cancel_flagged_share_last_100() == pytest.approx(0.30)
    # more than 100: push out old flagged ones
    m3 = PredictionMonitor(log_path=tmp_path / "p3.jsonl", cancel_window=100)
    for _ in range(100):
        m3.record_request_start()
        m3.record_success(endpoint="/predict/cancel-risk", model_version="v", prediction={"flag": 1}, confidence=0.9, latency_ms=1.0, cancel_flag=1)
    for _ in range(100):
        m3.record_request_start()
        m3.record_success(endpoint="/predict/cancel-risk", model_version="v", prediction={"flag": 0}, confidence=0.1, latency_ms=1.0, cancel_flag=0)
    assert m3.cancel_flagged_share_last_100() == pytest.approx(0.0)
    # no cancellation predictions
    m4 = PredictionMonitor(log_path=tmp_path / "p4.jsonl", cancel_window=100)
    assert m4.cancel_flagged_share_last_100() == 0.0


def test_eta_request_logs_valid_json_and_no_sensitive_fields(client, temp_monitor):
    resp = client.post("/predict/eta", json=RAW_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "eta-lasso-final-v1"
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 1
    e = entries[0]
    assert e["endpoint"] == "/predict/eta"
    assert e["model_version"] == "eta-lasso-final-v1"
    assert e["prediction"]["eta_minutes"] == pytest.approx(body["eta_minutes"])
    assert e["confidence"] is None
    assert isinstance(e["latency_ms"], (int, float)) and e["latency_ms"] >= 0
    assert e["timestamp"].endswith("Z")
    # no sensitive fields
    dumped = json.dumps(e).lower()
    for forbidden in ["order_ts", "customer_id", "restaurant_id", "address", "phone", "email", "payment_mode", "upi"]:
        assert forbidden not in dumped
    # raw request body not logged
    assert "promo_used" not in dumped
    assert "distance_km" not in dumped


def test_cancel_request_logs_probability_confidence_and_flag(client, temp_monitor):
    resp = client.post("/predict/cancel-risk", json=RAW_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 1
    e = entries[0]
    assert e["endpoint"] == "/predict/cancel-risk"
    assert e["model_version"] == body["model_version"]
    assert e["prediction"]["cancel_probability"] == pytest.approx(body["cancel_probability"])
    assert e["prediction"]["flag"] == body["flag"]
    assert e["confidence"] == pytest.approx(body["cancel_probability"])
    assert e["latency_ms"] >= 0


def test_support_request_logs_without_question_or_policy_text(client, temp_monitor):
    question = "How long does a refund take after cancellation?"
    resp = client.post("/support/ask", json={"question": question})
    assert resp.status_code == 200
    body = resp.json()
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 1
    e = entries[0]
    assert e["endpoint"] == "/support/ask"
    assert e["prediction"]["refused"] == body["refused"]
    assert "source_doc_ids" in e["prediction"]
    dumped = json.dumps(e)
    assert question not in dumped
    # ensure no full answer text / policy text / question fields
    assert "answer" not in e["prediction"]
    assert "text" not in e["prediction"]
    assert "question" not in e
    assert "support_status" not in e
    # top-level log should not contain request body fields
    assert "raw_request" not in e
    assert "body" not in e
    # confidence is top_dense_similarity or null
    if body.get("guardrail_decisions", {}).get("similarity_threshold", {}).get("top_dense_similarity") is not None:
        assert e["confidence"] == pytest.approx(body["guardrail_decisions"]["similarity_threshold"]["top_dense_similarity"])
    else:
        assert e["confidence"] is None


def test_multiple_requests_append_separate_lines(client, temp_monitor):
    for _ in range(3):
        r = client.post("/predict/eta", json=RAW_PAYLOAD)
        assert r.status_code == 200
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 3
    assert all(e["endpoint"] == "/predict/eta" for e in entries)


def test_invalid_eta_validation_logs_safe_error_record(client, temp_monitor):
    bad = dict(RAW_PAYLOAD)
    bad["items"] = 0
    before = temp_monitor.snapshot()
    resp = client.post("/predict/eta", json=bad)
    assert resp.status_code == 422
    after = temp_monitor.snapshot()
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 1
    e = entries[0]
    assert e["endpoint"] == "/predict/eta"
    assert e["prediction"] is None
    assert e["confidence"] is None
    assert isinstance(e["latency_ms"], (int, float)) and e["latency_ms"] >= 0
    assert e["timestamp"].endswith("Z")
    assert after["total_prediction_requests"] == before["total_prediction_requests"] + 1
    assert after["total_prediction_errors"] == before["total_prediction_errors"] + 1
    assert after["successful_predictions"] == before["successful_predictions"]
    dumped = json.dumps(e).lower()
    # no raw request body / sensitive values
    assert "customer_id" not in dumped
    assert "order_ts" not in dumped
    assert "restaurant_id" not in dumped
    assert "1988" not in dumped
    assert "740022" not in dumped


def test_invalid_cancel_risk_validation_logs_safe_error_record(client, temp_monitor):
    bad = dict(RAW_PAYLOAD)
    bad["items"] = 0
    before = temp_monitor.snapshot()
    resp = client.post("/predict/cancel-risk", json=bad)
    assert resp.status_code == 422
    after = temp_monitor.snapshot()
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 1
    e = entries[0]
    assert e["endpoint"] == "/predict/cancel-risk"
    assert e["prediction"] is None
    assert e["confidence"] is None
    assert e["latency_ms"] >= 0
    assert after["total_prediction_requests"] == before["total_prediction_requests"] + 1
    assert after["total_prediction_errors"] == before["total_prediction_errors"] + 1
    assert after["successful_predictions"] == before["successful_predictions"]
    dumped = json.dumps(e).lower()
    assert "customer_id" not in dumped
    assert "1988" not in dumped


def test_invalid_support_validation_logs_safe_error_record(client, temp_monitor):
    bad = {"question": ""}  # min_length=1 fails validation
    before = temp_monitor.snapshot()
    resp = client.post("/support/ask", json=bad)
    assert resp.status_code == 422
    after = temp_monitor.snapshot()
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 1
    e = entries[0]
    assert e["endpoint"] == "/support/ask"
    assert e["prediction"] is None
    assert e["confidence"] is None
    assert e["latency_ms"] >= 0
    assert after["total_prediction_requests"] == before["total_prediction_requests"] + 1
    assert after["total_prediction_errors"] == before["total_prediction_errors"] + 1
    assert after["successful_predictions"] == before["successful_predictions"]
    dumped = json.dumps(e)
    # no request payload/question value logged
    assert "question" not in e
    assert "body" not in e
    assert "detail" not in e


def test_handler_exception_logs_once_no_double_count(temp_monitor, monkeypatch):
    def boom(_frame):
        raise RuntimeError("boom")

    with TestClient(app_main.app, raise_server_exceptions=False) as c:
        monkeypatch.setattr(app_main, "_predict_eta", boom)
        before = temp_monitor.snapshot()
        resp = c.post("/predict/eta", json=RAW_PAYLOAD)
    assert resp.status_code == 500
    after = temp_monitor.snapshot()
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 1
    e = entries[0]
    assert e["endpoint"] == "/predict/eta"
    assert e["prediction"] is None
    assert e["confidence"] is None
    assert e["latency_ms"] >= 0
    assert after["total_prediction_requests"] == before["total_prediction_requests"] + 1
    assert after["total_prediction_errors"] == before["total_prediction_errors"] + 1
    assert after["successful_predictions"] == before["successful_predictions"]


def test_monitor_snapshot_after_mixed_requests(client, temp_monitor):
    reset_monitor(log_path=temp_monitor.log_path, clear_log_file=True)
    assert client.post("/predict/eta", json=RAW_PAYLOAD).status_code == 200
    assert client.post("/predict/cancel-risk", json=RAW_PAYLOAD).status_code == 200
    assert client.post("/support/ask", json={"question": "How long does a refund take after cancellation?"}).status_code == 200
    snap = temp_monitor.snapshot()
    assert snap["total_prediction_requests"] == 3
    assert snap["total_prediction_errors"] == 0
    assert snap["successful_predictions"] == 3
    assert snap["latency"]["count"] == 3
    assert snap["latency"]["p50_ms"] is not None
    assert snap["latency"]["p95_ms"] is not None
    assert snap["latency"]["p99_ms"] is not None
    entries = _read_log_entries(temp_monitor.log_path)
    assert len(entries) == 3
