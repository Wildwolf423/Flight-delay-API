from __future__ import annotations

from src.schemas import FlightPredictionRequest


def test_prediction_request_normalizes_operational_codes() -> None:
    payload = FlightPredictionRequest(
        origin_airport=" ams ",
        destination_airport="cdg",
        aircraft_type="b737",
        scheduled_departure_hour=18,
        day_of_week=5,
        month=7,
        route_distance_km=430,
        previous_leg_delay_minutes=20,
        turnaround_time_minutes=35,
        weather_severity=0.7,
        airport_congestion_score=0.8,
        crew_change_required=True,
        maintenance_flag=False,
    )

    assert payload.origin_airport == "AMS"
    assert payload.destination_airport == "CDG"
    assert payload.aircraft_type == "B737"
