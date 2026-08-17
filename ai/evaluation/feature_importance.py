"""
NeuroScreen - Random Forest Feature Importance

Phase 4.3

Purpose:
    Analyze which sensor-derived features contribute most
    to the Random Forest Parkinson's screening model.

Input:
    ai/models/baseline_random_forest.joblib
    ai/datasets/processed/pads/train.csv

Output:
    ai/evaluation/results/feature_importance.csv
    ai/evaluation/results/feature_importance.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import joblib


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "ai"
    / "models"
    / "baseline_random_forest.joblib"
)

TRAIN_DATA_PATH = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "processed"
    / "pads"
    / "train.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
)

CSV_OUTPUT = (
    RESULTS_DIR
    / "feature_importance.csv"
)

PNG_OUTPUT = (
    RESULTS_DIR
    / "feature_importance.png"
)


# ============================================================
# CONFIGURATION
# ============================================================

TOP_N = 20

TARGET_COLUMN = "label"

NON_FEATURE_COLUMNS = {
    "patient_id",
    "condition",
    "label",
    "gender",
    "handedness",
    "task",
    "wrist",
    "sampling_rate",
    "source_file",
    "split",
}


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - Feature Importance Analysis"
    )

    # --------------------------------------------------------
    # Validate files
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("VALIDATING INPUT FILES")
    print("=" * 70)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    if not TRAIN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found:\n"
            f"{TRAIN_DATA_PATH}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"OK - Model:\n{MODEL_PATH}"
    )

    print(
        f"OK - Training data:\n"
        f"{TRAIN_DATA_PATH}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LOADING RANDOM FOREST MODEL")
    print("=" * 70)

    model = joblib.load(
        MODEL_PATH
    )

    # The baseline model is a RandomForestClassifier directly,
    # unlike the Logistic Regression Pipeline.

    if not hasattr(
        model,
        "feature_importances_",
    ):
        raise TypeError(
            "Loaded model does not provide "
            "feature_importances_."
        )

    importances = (
        model.feature_importances_
    )

    print(
        f"Number of model features: "
        f"{len(importances)}"
    )

    # --------------------------------------------------------
    # Load training dataset
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LOADING TRAINING DATA")
    print("=" * 70)

    dataframe = pd.read_csv(
        TRAIN_DATA_PATH
    )

    if dataframe.empty:
        raise ValueError(
            "Training dataset is empty."
        )

    print(
        f"Training records: "
        f"{len(dataframe)}"
    )

    # --------------------------------------------------------
    # Reproduce the exact feature selection
    # used during baseline training.
    # --------------------------------------------------------

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in NON_FEATURE_COLUMNS
    ]

    feature_dataframe = dataframe[
        feature_columns
    ].select_dtypes(
        include="number"
    )

    feature_dataframe = (
        feature_dataframe
        .replace(
            [float("inf"), float("-inf")],
            float("nan"),
        )
        .fillna(0.0)
    )

    feature_names = list(
        feature_dataframe.columns
    )

    print(
        f"Numerical features found: "
        f"{len(feature_names)}"
    )

    # --------------------------------------------------------
    # Verify feature count
    # --------------------------------------------------------

    if len(feature_names) != len(
        importances
    ):
        raise ValueError(
            "Feature count mismatch!\n"
            f"Model expects {len(importances)} "
            f"features, but dataset contains "
            f"{len(feature_names)}."
        )

    # --------------------------------------------------------
    # Create feature importance table
    # --------------------------------------------------------

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance_df[
        "importance_percent"
    ] = (
        importance_df["importance"]
        * 100
    )

    importance_df[
        "cumulative_importance"
    ] = (
        importance_df["importance"]
        .cumsum()
    )

    # --------------------------------------------------------
    # Display top features
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        f"TOP {TOP_N} FEATURES"
    )
    print("=" * 70)

    top_features = importance_df.head(
        TOP_N
    )

    for index, row in top_features.iterrows():

        print(
            f"{index + 1:2d}. "
            f"{row['feature']:<35} "
            f"{row['importance']:.6f} "
            f"({row['importance_percent']:.2f}%)"
        )

    # --------------------------------------------------------
    # Save complete CSV
    # --------------------------------------------------------

    importance_df.to_csv(
        CSV_OUTPUT,
        index=False,
    )

    print()
    print(
        f"Saved complete feature importance:\n"
        f"{CSV_OUTPUT}"
    )

    # --------------------------------------------------------
    # Create chart
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CREATING FEATURE IMPORTANCE CHART")
    print("=" * 70)

    plot_df = (
        importance_df
        .head(TOP_N)
        .sort_values(
            "importance",
            ascending=True,
        )
    )

    plt.figure(
        figsize=(10, 8)
    )

    plt.barh(
        plot_df["feature"],
        plot_df["importance"],
    )

    plt.xlabel(
        "Random Forest Feature Importance"
    )

    plt.ylabel(
        "Sensor-derived Feature"
    )

    plt.title(
        "NeuroScreen - Top Sensor Features"
    )

    plt.tight_layout()

    plt.savefig(
        PNG_OUTPUT,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved chart:\n{PNG_OUTPUT}"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    total_importance = (
        importance_df["importance"]
        .sum()
    )

    top_5_importance = (
        importance_df
        .head(5)["importance"]
        .sum()
    )

    top_10_importance = (
        importance_df
        .head(10)["importance"]
        .sum()
    )

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE SUMMARY")
    print("=" * 70)

    print(
        f"Total feature importance: "
        f"{total_importance:.6f}"
    )

    print(
        f"Top 5 cumulative importance: "
        f"{top_5_importance:.4f} "
        f"({top_5_importance * 100:.2f}%)"
    )

    print(
        f"Top 10 cumulative importance: "
        f"{top_10_importance:.4f} "
        f"({top_10_importance * 100:.2f}%)"
    )

    print()
    print(
        "Most important feature:"
    )

    print(
        f"  {importance_df.iloc[0]['feature']}"
    )

    print(
        f"  Importance: "
        f"{importance_df.iloc[0]['importance']:.6f}"
    )

    print()
    print("=" * 70)
    print(
        "PHASE 4.3 FEATURE IMPORTANCE COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()