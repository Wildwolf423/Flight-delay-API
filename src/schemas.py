"""Pydantic request and response schemas for the prediction API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FlightPredictionRequest(BaseModel):
    """Operational features available before scheduled departure."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    origin_airport: str = Field(..., min_length=3, max_length=3)
    destination_airport: str = Field(..., min_length=3, max_length=3)
    aircraft_type: str = Field(..., min_length=3, max_length=5)
    scheduled_departure_hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=1, le=7)
    month: int = Field(..., ge=1, le=12)
    route_distance_km: float = Field(..., gt=0)
    previous_leg_delay_minutes: float = Field(..., ge=0)
    turnaround_time_minutes: float = Field(..., gt=0)
    weather_severity: float = Field(..., ge=0.0, le=1.0)
    airport_congestion_score: float = Field(..., ge=0.0, le=1.0)
    crew_change_required: bool
    maintenance_flag: bool

    @field_validator("origin_airport", "destination_airport", "aircraft_type", mode="before")
    @classmethod
    def normalize_codes(cls, value: Any) -> Any:
        """Normalize operational codes before validation and prediction."""
        if isinstance(value, str):
            return value.strip().upper()
        return value


class FlightPredictionResponse(BaseModel):
    """Prediction output returned to operational users."""

    delay_risk_prediction: int
    delay_risk_probability: float
    risk_level: str
    explanation: str
