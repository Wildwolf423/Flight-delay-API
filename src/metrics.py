"""Shared model evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

ArrayLike = Sequence[float] | Sequence[int] | np.ndarray | pd.Series


def calculate_classification_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_probability: ArrayLike,
) -> dict[str, float]:
    """Calculate the standard classification metrics used across the project."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
    }
