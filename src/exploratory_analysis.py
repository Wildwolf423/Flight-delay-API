"""Create exploratory analysis charts for the synthetic flight dataset."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, RAW_DATA_PATH, RANDOM_STATE, ensure_directories
from src.features import NUMERICAL_FEATURES, build_preprocessor, normalize_feature_frame, split_features_target
from src.generate_data import generate_flight_data, save_dataset


def _load_or_create_dataset() -> pd.DataFrame:
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)

    df = generate_flight_data()
    save_dataset(df)
    return df


def _save_delay_risk_distribution(df: pd.DataFrame) -> None:
    counts = df["delay_risk"].value_counts().sort_index()
    labels = ["No delay risk", "Delay risk"]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, counts.values, color=["#2f6f73", "#c8504f"])
    plt.title("Delay Risk Distribution")
    plt.ylabel("Number of flights")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "delay_risk_distribution.png", dpi=150)
    plt.close()


def _save_average_delay_by_weather(df: pd.DataFrame) -> None:
    weather_bins = pd.cut(
        df["weather_severity"],
        bins=[0.0, 0.25, 0.5, 0.75, 1.0],
        labels=["Clear", "Moderate", "Poor", "Severe"],
        include_lowest=True,
    )
    averages = df.groupby(weather_bins, observed=True)["delay_minutes"].mean()

    plt.figure(figsize=(8, 5))
    plt.bar(averages.index.astype(str), averages.values, color="#587d9f")
    plt.title("Average Delay by Weather Severity")
    plt.ylabel("Average delay minutes")
    plt.xlabel("Weather severity band")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "average_delay_by_weather.png", dpi=150)
    plt.close()


def _save_average_delay_by_congestion(df: pd.DataFrame) -> None:
    congestion_bins = pd.cut(
        df["airport_congestion_score"],
        bins=[0.0, 0.35, 0.55, 0.75, 1.0],
        labels=["Low", "Moderate", "High", "Severe"],
        include_lowest=True,
    )
    averages = df.groupby(congestion_bins, observed=True)["delay_minutes"].mean()

    plt.figure(figsize=(8, 5))
    plt.bar(averages.index.astype(str), averages.values, color="#7c6a9c")
    plt.title("Average Delay by Airport Congestion")
    plt.ylabel("Average delay minutes")
    plt.xlabel("Congestion band")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "average_delay_by_congestion.png", dpi=150)
    plt.close()


def _save_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_columns = NUMERICAL_FEATURES + ["delay_minutes", "delay_risk"]
    corr = df[numeric_columns].corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    image = plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(image, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation of Numerical Flight Features")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "numerical_feature_correlation.png", dpi=150)
    plt.close()


def _save_feature_importance(df: pd.DataFrame) -> None:
    X, y = split_features_target(df)
    X = normalize_feature_frame(X)

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    min_samples_leaf=5,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )
    model.fit(X, y)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    order = np.argsort(importances)[-12:]

    labels = [feature_names[index].replace("numeric__", "").replace("categorical__", "") for index in order]

    plt.figure(figsize=(9, 6))
    plt.barh(labels, importances[order], color="#3f7d5c")
    plt.title("Top Features Influencing Delay Risk")
    plt.xlabel("Random Forest importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "top_feature_importance.png", dpi=150)
    plt.close()


def run_eda() -> None:
    """Run all EDA outputs."""
    ensure_directories()
    df = _load_or_create_dataset()
    _save_delay_risk_distribution(df)
    _save_average_delay_by_weather(df)
    _save_average_delay_by_congestion(df)
    _save_correlation_heatmap(df)
    _save_feature_importance(df)


def main() -> None:
    run_eda()
    print(f"Saved exploratory analysis figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
