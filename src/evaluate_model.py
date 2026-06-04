"""Evaluate the saved flight delay model."""

from __future__ import annotations

import joblib
import matplotlib
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, MODEL_PATH, TEST_DATA_PATH, ensure_directories
from src.features import normalize_feature_frame, split_features_target


def evaluate_saved_model() -> dict[str, float]:
    """Load the saved model, evaluate it, and write a confusion matrix chart."""
    ensure_directories()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run: python -m src.train_model")
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(f"Test dataset not found at {TEST_DATA_PATH}. Run: python -m src.train_model")

    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    X_test, y_test = split_features_target(test_df)
    X_test = normalize_feature_frame(X_test)

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_probability),
    }

    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["No delay risk", "Delay risk"],
        cmap="Blues",
        values_format="d",
    )
    display.ax_.set_title("Flight Delay Risk Confusion Matrix")
    plt.tight_layout()
    output_path = FIGURES_DIR / "confusion_matrix.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    return metrics


def main() -> None:
    metrics = evaluate_saved_model()
    print("\nSaved model evaluation:")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.3f}")
    print(f"\nSaved confusion matrix to: {FIGURES_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
