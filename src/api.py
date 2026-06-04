"""FastAPI application for flight delay risk predictions."""

from __future__ import annotations

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.config import MODEL_PATH
from src.features import build_prediction_explanation, normalize_feature_frame, risk_level_from_probability
from src.schemas import FlightPredictionRequest, FlightPredictionResponse

app = FastAPI(
    title="Flight Delay Prediction API",
    description="Predicts airline flight delay risk from operational features.",
    version="1.0.0",
)

_MODEL = None


def load_model():
    """Load the trained model pipeline once per process."""
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model not found at {MODEL_PATH}. Run: python -m src.train_model",
            )
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


@app.get("/health")
def health() -> dict[str, str | bool]:
    """Return API status and whether a trained model file exists."""
    return {
        "status": "ok",
        "model_available": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict", response_model=FlightPredictionResponse)
def predict_delay_risk(payload: FlightPredictionRequest) -> FlightPredictionResponse:
    """Predict delay risk for one scheduled flight."""
    payload_dict = payload.model_dump()
    model_input = normalize_feature_frame(pd.DataFrame([payload_dict]))
    model = load_model()

    probability = float(model.predict_proba(model_input)[0][1])
    probability = max(0.0, min(1.0, probability))
    prediction = int(probability >= 0.5)
    risk_level = risk_level_from_probability(probability)
    explanation = build_prediction_explanation(payload_dict, probability)

    return FlightPredictionResponse(
        delay_risk_prediction=prediction,
        delay_risk_probability=round(probability, 4),
        risk_level=risk_level,
        explanation=explanation,
    )
