"""Train and compare flight delay risk models."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_DATA_PATH,
    ensure_directories,
)
from src.features import build_preprocessor, normalize_feature_frame, split_features_target
from src.generate_data import generate_flight_data, save_dataset


def _load_or_create_dataset() -> pd.DataFrame:
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)

    print("Raw dataset not found. Generating synthetic data first.")
    df = generate_flight_data()
    save_dataset(df)
    return df


def _candidate_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=14,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def _evaluate_predictions(y_true: pd.Series, y_pred: list[int], y_probability: list[float]) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_probability),
    }


def train_and_select_model() -> tuple[str, Pipeline, pd.DataFrame]:
    """Train all candidates, select the best model, and return metrics."""
    ensure_directories()
    df = _load_or_create_dataset()
    X, y = split_features_target(df)
    X = normalize_feature_frame(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    test_df = X_test.copy()
    test_df["delay_risk"] = y_test.values
    test_df.to_csv(TEST_DATA_PATH, index=False)

    results: list[dict[str, float | str]] = []
    trained_models: dict[str, Pipeline] = {}

    for model_name, pipeline in _candidate_models().items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_probability = pipeline.predict_proba(X_test)[:, 1]
        metrics = _evaluate_predictions(y_test, y_pred, y_probability)
        results.append({"model": model_name, **metrics})
        trained_models[model_name] = pipeline

    metrics_df = pd.DataFrame(results).sort_values(
        by=["roc_auc", "f1"],
        ascending=False,
    )
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model = trained_models[best_model_name]

    joblib.dump(best_model, MODEL_PATH)
    metrics_payload = {
        "best_model": best_model_name,
        "metrics": metrics_df.to_dict(orient="records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return best_model_name, best_model, metrics_df


def main() -> None:
    best_model_name, _, metrics_df = train_and_select_model()
    print("\nModel comparison:")
    print(metrics_df.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nBest model: {best_model_name}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved test dataset to: {TEST_DATA_PATH}")


if __name__ == "__main__":
    main()
