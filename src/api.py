"""FastAPI application for flight delay risk predictions."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException

from src.config import MODEL_PATH
from src.prediction_service import ModelNotFoundError, predict_from_features
from src.schemas import FlightPredictionRequest, FlightPredictionResponse

app = FastAPI(
    title="Flight Delay Prediction API",
    description="Predicts airline flight delay risk from operational features.",
    version="1.0.0",
)

@app.get("/health")
def health() -> dict[str, str | bool]:
    """Return API status and whether a trained model file exists."""
    return {
        "status": "ok",
        "model_available": MODEL_PATH.exists(),
        "model_name": MODEL_PATH.name,
    }


@app.post("/predict", response_model=FlightPredictionResponse)
def predict_delay_risk(payload: FlightPredictionRequest) -> FlightPredictionResponse:
    """Predict delay risk for one scheduled flight."""
    payload_dict = payload.model_dump()
    try:
        prediction = predict_from_features(payload_dict)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return FlightPredictionResponse(**asdict(prediction))
