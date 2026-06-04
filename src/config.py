"""Central project configuration."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = RAW_DATA_DIR / "flight_operations.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_dataset.csv"
MODEL_PATH = Path(
    os.environ.get("FLIGHT_DELAY_MODEL_PATH", str(MODELS_DIR / "flight_delay_model.joblib"))
)
METRICS_PATH = REPORTS_DIR / "model_metrics.json"

RANDOM_STATE = 42
DEFAULT_N_ROWS = 15_000
PREDICTION_THRESHOLD = 0.50
TARGET_COLUMN = "delay_risk"
DELAY_MINUTES_COLUMN = "delay_minutes"


def ensure_directories() -> None:
    """Create all runtime output directories."""
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
