"""Model loading and prediction logic for the API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import MODEL_PATH, PREDICTION_THRESHOLD
from src.features import build_prediction_explanation, normalize_feature_frame, risk_level_from_probability

_MODEL: Pipeline | None = None


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model artifact is not available."""


@dataclass(frozen=True)
class DelayPrediction:
    """Business-facing prediction result."""

    delay_risk_prediction: int
    delay_risk_probability: float
    risk_level: str
    explanation: str


def load_model() -> Pipeline:
    """Load the trained model pipeline once per process."""
    global _MODEL

    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise ModelNotFoundError(
                f"Model artifact not found at {MODEL_PATH}. Run `python -m src.train_model` first."
            )
        _MODEL = joblib.load(MODEL_PATH)

    return _MODEL


def predict_from_features(features: Mapping[str, Any], model: Pipeline | None = None) -> DelayPrediction:
    """Predict delay risk from one set of operational flight features."""
    active_model = load_model() if model is None else model
    model_input = normalize_feature_frame(pd.DataFrame([dict(features)]))

    probability = float(active_model.predict_proba(model_input)[0][1])
    probability = max(0.0, min(1.0, probability))
    prediction = int(probability >= PREDICTION_THRESHOLD)

    return DelayPrediction(
        delay_risk_prediction=prediction,
        delay_risk_probability=round(probability, 4),
        risk_level=risk_level_from_probability(probability),
        explanation=build_prediction_explanation(features, probability),
    )
