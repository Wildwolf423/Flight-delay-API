from __future__ import annotations

import numpy as np

from src.prediction_service import predict_from_features


class DummyModel:
    def predict_proba(self, rows):
        return np.array([[0.22, 0.78]])


def test_predict_from_features_returns_business_prediction() -> None:
    prediction = predict_from_features(
        {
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
        },
        model=DummyModel(),
    )

    assert prediction.delay_risk_prediction == 1
    assert prediction.delay_risk_probability == 0.78
    assert prediction.risk_level == "High"
    assert "High risk driven by" in prediction.explanation
