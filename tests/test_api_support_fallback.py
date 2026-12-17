from fastapi.testclient import TestClient

import app.main as main


def test_support_ask_returns_refusal_when_retrieval_unavailable(monkeypatch):
    def _boom():
        raise FileNotFoundError("missing chroma_store")

    monkeypatch.setattr(main, "_load_support_components", _boom)

    with TestClient(main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        eta = client.post("/predict/eta", json={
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
        })
        assert eta.status_code == 200
        assert "eta_minutes" in eta.json()

        resp = client.post("/support/ask", json={"question": "How long does a refund take?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["refused"] is True
        assert body["answer"] == "I don't have information about that. Please contact support."
        assert body["sources"] == []
        assert body["support_status"]["available"] is False
