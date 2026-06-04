"""Shared feature definitions and prediction helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TARGET_COLUMN

CATEGORICAL_FEATURES = [
    "origin_airport",
    "destination_airport",
    "aircraft_type",
]

NUMERICAL_FEATURES = [
    "scheduled_departure_hour",
    "day_of_week",
    "month",
    "route_distance_km",
    "previous_leg_delay_minutes",
    "turnaround_time_minutes",
    "weather_severity",
    "airport_congestion_score",
    "crew_change_required",
    "maintenance_flag",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing shared by all model candidates."""
    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and binary target from a flight operations dataframe."""
    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def normalize_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Keep model features in a stable order and encode bools as 0/1."""
    missing_columns = set(FEATURE_COLUMNS) - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Input data is missing required columns: {missing}")

    normalized = df[FEATURE_COLUMNS].copy()
    for column in ["crew_change_required", "maintenance_flag"]:
        normalized[column] = normalized[column].astype(int)
    return normalized


def risk_level_from_probability(probability: float) -> str:
    """Map a delay-risk probability into a business-friendly risk band."""
    if probability < 0.35:
        return "Low"
    if probability < 0.65:
        return "Medium"
    return "High"


def build_prediction_explanation(features: Mapping[str, Any], probability: float) -> str:
    """Create a concise explanation based on the strongest operational drivers."""
    drivers: list[str] = []

    weather = float(features.get("weather_severity", 0.0))
    congestion = float(features.get("airport_congestion_score", 0.0))
    previous_delay = float(features.get("previous_leg_delay_minutes", 0.0))
    turnaround = float(features.get("turnaround_time_minutes", 999.0))
    departure_hour = int(features.get("scheduled_departure_hour", 12))

    if weather >= 0.7:
        drivers.append("severe weather")
    elif weather >= 0.45:
        drivers.append("moderate weather")

    if congestion >= 0.75:
        drivers.append("high airport congestion")
    elif congestion >= 0.55:
        drivers.append("elevated airport congestion")

    if previous_delay >= 30:
        drivers.append("large inbound aircraft delay")
    elif previous_delay >= 15:
        drivers.append("inbound aircraft delay")

    if turnaround < 35:
        drivers.append("very tight turnaround")
    elif turnaround < 45:
        drivers.append("tight turnaround")

    if bool(features.get("maintenance_flag", False)):
        drivers.append("maintenance flag")

    if bool(features.get("crew_change_required", False)):
        drivers.append("crew change")

    if departure_hour in {7, 8, 9, 17, 18, 19, 20}:
        drivers.append("peak departure bank")

    risk_level = risk_level_from_probability(probability).lower()
    if not drivers:
        return f"{risk_level.title()} risk with no major operational stressor in the submitted features."

    if len(drivers) == 1:
        driver_text = drivers[0]
    else:
        driver_text = ", ".join(drivers[:-1]) + f", and {drivers[-1]}"

    return f"{risk_level.title()} risk driven by {driver_text}."
