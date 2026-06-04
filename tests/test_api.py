from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from src import api
from src import prediction_service


class DummyModel:
    def predict_proba(self, rows):
        return np.array([[0.18, 0.82]])


def _sample_payload() -> dict[str, object]:
    return {
        "origin_airport": "AMS",
        "destination_airport": "CDG",
        "aircraft_type": "B737",
        "scheduled_departure_hour": 18,
        "day_of_week": 5,
        "month": 7,
        "route_distance_km": 430,
        "previous_leg_delay_minutes": 20,
        "turnaround_time_minutes": 35,
        "weather_severity": 0.7,
        "airport_congestion_score": 0.8,
        "crew_change_required": True,
        "maintenance_flag": False,
    }


def test_health_endpoint_returns_200() -> None:
    client = TestClient(api.app)

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_available" in body
    assert body["model_name"] == "flight_delay_model.joblib"
    assert "model_path" not in body


def test_prediction_endpoint_returns_valid_probability(monkeypatch) -> None:
    monkeypatch.setattr(prediction_service, "load_model", lambda: DummyModel())
    client = TestClient(api.app)

    response = client.post("/predict", json=_sample_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["delay_risk_prediction"] in {0, 1}
    assert 0 <= body["delay_risk_probability"] <= 1
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert isinstance(body["explanation"], str)
    assert body["explanation"]
