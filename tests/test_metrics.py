from __future__ import annotations

from pytest import approx

from src.metrics import calculate_classification_metrics


def test_calculate_classification_metrics_returns_expected_values() -> None:
    metrics = calculate_classification_metrics(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        y_probability=[0.1, 0.6, 0.7, 0.8],
    )

    assert metrics["accuracy"] == approx(0.75)
    assert metrics["precision"] == approx(2 / 3)
    assert metrics["recall"] == approx(1.0)
    assert metrics["f1"] == approx(0.8)
    assert metrics["roc_auc"] == approx(1.0)
