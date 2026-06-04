from __future__ import annotations

from src.features import (
    FEATURE_COLUMNS,
    build_prediction_explanation,
    normalize_feature_frame,
    risk_level_from_probability,
)
from src.generate_data import REQUIRED_COLUMNS, generate_flight_data


def test_generate_flight_data_has_required_columns_and_target_logic() -> None:
    df = generate_flight_data(n_rows=500, random_state=123)

    assert len(df) == 500
    assert set(REQUIRED_COLUMNS).issubset(df.columns)
    assert (df["delay_risk"] == (df["delay_minutes"] >= 15).astype(int)).all()
    assert df["delay_risk"].nunique() == 2


def test_generate_flight_data_rejects_invalid_row_count() -> None:
    try:
        generate_flight_data(n_rows=0)
    except ValueError as exc:
        assert "positive integer" in str(exc)
    else:
        raise AssertionError("generate_flight_data should reject non-positive row counts.")


def test_generated_data_has_realistic_delay_drivers() -> None:
    df = generate_flight_data(n_rows=3_000, random_state=321)

    bad_weather_delay = df.loc[df["weather_severity"] >= 0.7, "delay_minutes"].mean()
    clear_weather_delay = df.loc[df["weather_severity"] <= 0.25, "delay_minutes"].mean()
    high_congestion_delay = df.loc[df["airport_congestion_score"] >= 0.75, "delay_minutes"].mean()
    low_congestion_delay = df.loc[df["airport_congestion_score"] <= 0.45, "delay_minutes"].mean()

    assert bad_weather_delay > clear_weather_delay
    assert high_congestion_delay > low_congestion_delay


def test_normalize_feature_frame_orders_features_and_converts_bools() -> None:
    df = generate_flight_data(n_rows=5, random_state=99)
    normalized = normalize_feature_frame(df)

    assert list(normalized.columns) == FEATURE_COLUMNS
    assert set(normalized["crew_change_required"].unique()).issubset({0, 1})
    assert set(normalized["maintenance_flag"].unique()).issubset({0, 1})


def test_risk_level_and_explanation_are_business_readable() -> None:
    features = {
        "scheduled_departure_hour": 18,
        "previous_leg_delay_minutes": 25,
        "turnaround_time_minutes": 32,
        "weather_severity": 0.8,
        "airport_congestion_score": 0.82,
        "crew_change_required": True,
        "maintenance_flag": False,
    }

    assert risk_level_from_probability(0.2) == "Low"
    assert risk_level_from_probability(0.5) == "Medium"
    assert risk_level_from_probability(0.8) == "High"
    assert "High risk driven by" in build_prediction_explanation(features, 0.8)
