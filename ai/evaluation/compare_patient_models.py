"""
NeuroScreen - Final Patient-Level Model Comparison

Phase 5.7

Compares the final patient-level performance of:

1. Random Forest
2. Baseline 1D CNN with validation-selected threshold

The CNN threshold was selected using validation patients only
and then frozen before evaluating the test patients.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results"


RF_METRICS_FILE = (
    RESULTS_DIR / "patient_level_metrics.csv"
)

CNN_METRICS_FILE = (
    RESULTS_DIR / "cnn_threshold_test_metrics.csv"
)

CNN_THRESHOLD_FILE = (
    RESULTS_DIR / "cnn_selected_threshold.csv"
)

OUTPUT_COMPARISON_FILE = (
    RESULTS_DIR / "patient_model_comparison.csv"
)

OUTPUT_CHART_FILE = (
    RESULTS_DIR / "patient_model_comparison.png"
)


# ============================================================
# CONSTANTS
# ============================================================

REQUIRED_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
]


# ============================================================
# DISPLAY HELPERS
# ============================================================

def print_section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_metric_table(df: pd.DataFrame) -> None:
    display_df = df.copy()

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    for column in metric_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(
                lambda x: f"{x:.4f}"
            )

    print(display_df.to_string(index=False))


# ============================================================
# VALIDATION
# ============================================================

def validate_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )

    print(f"OK - {description}:")
    print(path)


def normalize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize common naming variations used by previous
    NeuroScreen evaluation scripts.
    """

    rename_map = {}

    for column in df.columns:
        normalized = column.strip().lower()

        if normalized in {"f1", "f1score", "f1-score"}:
            rename_map[column] = "f1_score"

        elif normalized in {"rocauc", "roc-auc", "roc_auc"}:
            rename_map[column] = "roc_auc"

        elif normalized == "accuracy":
            rename_map[column] = "accuracy"

        elif normalized == "precision":
            rename_map[column] = "precision"

        elif normalized == "recall":
            rename_map[column] = "recall"

    return df.rename(columns=rename_map)


# ============================================================
# LOAD RANDOM FOREST RESULTS
# ============================================================

def load_random_forest_results() -> pd.DataFrame:

    validate_file(
        RF_METRICS_FILE,
        "Random Forest patient-level metrics",
    )

    df = pd.read_csv(RF_METRICS_FILE)

    print()
    print("Random Forest metrics columns:")
    for column in df.columns:
        print(f"  {column}")

    df = normalize_metric_columns(df)

    # --------------------------------------------------------
    # The patient-level evaluation file contains two possible
    # strategies:
    #
    # Patient Majority Voting
    # Patient Average Probability
    #
    # We select the strategy with the strongest F1 score.
    # --------------------------------------------------------

    available_metrics = [
        column
        for column in REQUIRED_METRICS
        if column in df.columns
    ]

    if not available_metrics:
        raise ValueError(
            "Could not find metric columns in Random Forest "
            "patient-level metrics file."
        )

    # Case 1:
    # The file contains one row per strategy.
    if "strategy" in df.columns:

        df["f1_score"] = pd.to_numeric(
            df["f1_score"],
            errors="coerce",
        )

        df = df.dropna(subset=["f1_score"])

        if df.empty:
            raise ValueError(
                "Random Forest metrics contain no valid F1 scores."
            )

        best_row = df.loc[df["f1_score"].idxmax()].copy()

        result = {
            "model": "Random Forest",
            "strategy": str(
                best_row.get("strategy", "Patient-Level")
            ),
            "threshold": "N/A",
        }

        for metric in REQUIRED_METRICS:
            result[metric] = float(best_row[metric])

        return pd.DataFrame([result])

    # Case 2:
    # The file already contains a single result row.
    row = df.iloc[0]

    result = {
        "model": "Random Forest",
        "strategy": "Patient-Level",
        "threshold": "N/A",
    }

    for metric in REQUIRED_METRICS:
        if metric not in df.columns:
            raise ValueError(
                f"Random Forest metrics missing: {metric}"
            )

        result[metric] = float(row[metric])

    return pd.DataFrame([result])


# ============================================================
# LOAD CNN RESULTS
# ============================================================

def load_cnn_results() -> pd.DataFrame:

    validate_file(
        CNN_METRICS_FILE,
        "CNN threshold test metrics",
    )

    validate_file(
        CNN_THRESHOLD_FILE,
        "CNN selected threshold",
    )

    metrics_df = pd.read_csv(CNN_METRICS_FILE)
    threshold_df = pd.read_csv(CNN_THRESHOLD_FILE)

    print()
    print("CNN metrics columns:")
    for column in metrics_df.columns:
        print(f"  {column}")

    metrics_df = normalize_metric_columns(metrics_df)

    # --------------------------------------------------------
    # Some versions of the threshold script may save one row
    # of metrics. Others may contain additional metadata.
    #
    # We locate the first valid row containing all metrics.
    # --------------------------------------------------------

    for metric in REQUIRED_METRICS:
        if metric not in metrics_df.columns:
            raise ValueError(
                f"CNN metrics missing required column: {metric}"
            )

    metrics_df[REQUIRED_METRICS] = metrics_df[
        REQUIRED_METRICS
    ].apply(pd.to_numeric, errors="coerce")

    valid_rows = metrics_df.dropna(
        subset=REQUIRED_METRICS
    )

    if valid_rows.empty:
        raise ValueError(
            "CNN threshold metrics contain no valid metric row."
        )

    row = valid_rows.iloc[0]

    # --------------------------------------------------------
    # Extract selected threshold.
    # --------------------------------------------------------

    threshold = None

    possible_threshold_columns = [
        "threshold",
        "selected_threshold",
        "validation_threshold",
    ]

    for column in possible_threshold_columns:
        if column in threshold_df.columns:

            values = pd.to_numeric(
                threshold_df[column],
                errors="coerce",
            ).dropna()

            if not values.empty:
                threshold = float(values.iloc[0])
                break

    # If the threshold file has no recognized column,
    # inspect the first numeric value.
    if threshold is None:

        numeric_values = (
            threshold_df
            .select_dtypes(include="number")
            .stack()
            .dropna()
        )

        if not numeric_values.empty:
            threshold = float(numeric_values.iloc[0])

    if threshold is None:
        raise ValueError(
            "Could not determine CNN selected threshold."
        )

    result = {
        "model": "Baseline 1D CNN",
        "strategy": "Patient Average Probability",
        "threshold": threshold,
    }

    for metric in REQUIRED_METRICS:
        result[metric] = float(row[metric])

    return pd.DataFrame([result])


# ============================================================
# CREATE COMPARISON
# ============================================================

def create_comparison() -> pd.DataFrame:

    print_section("LOADING FINAL PATIENT-LEVEL RESULTS")

    rf_df = load_random_forest_results()

    print()
    print("Random Forest patient-level result:")
    print_metric_table(rf_df)

    cnn_df = load_cnn_results()

    print()
    print("CNN patient-level result:")
    print_metric_table(cnn_df)

    comparison = pd.concat(
        [rf_df, cnn_df],
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Calculate mean of the five primary metrics.
    #
    # This is only a simple summary score.
    # It is NOT a clinical score.
    # --------------------------------------------------------

    comparison["mean_metric_score"] = comparison[
        REQUIRED_METRICS
    ].mean(axis=1)

    comparison = comparison.sort_values(
        by="mean_metric_score",
        ascending=False,
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "rank",
        range(1, len(comparison) + 1),
    )

    return comparison


# ============================================================
# METRIC WINNERS
# ============================================================

def print_metric_winners(
    comparison: pd.DataFrame,
) -> None:

    print_section("BEST MODEL BY PATIENT-LEVEL METRIC")

    for metric in REQUIRED_METRICS:

        best_index = comparison[metric].idxmax()

        model = comparison.loc[
            best_index,
            "model",
        ]

        value = comparison.loc[
            best_index,
            metric,
        ]

        print(
            f"{metric.replace('_', ' ').title():12s}: "
            f"{model:22s} ({value:.4f})"
        )


# ============================================================
# FINAL RANKING
# ============================================================

def print_final_ranking(
    comparison: pd.DataFrame,
) -> None:

    print_section("FINAL PATIENT-LEVEL MODEL RANKING")

    for _, row in comparison.iterrows():

        print(
            f"{int(row['rank'])}. "
            f"{row['model']}"
        )

        print(
            f"   Strategy  : {row['strategy']}"
        )

        print(
            f"   Threshold : {row['threshold']}"
        )

        print(
            f"   Mean score: "
            f"{row['mean_metric_score']:.4f}"
        )

        print(
            f"   Accuracy  : "
            f"{row['accuracy']:.4f}"
        )

        print(
            f"   Precision : "
            f"{row['precision']:.4f}"
        )

        print(
            f"   Recall    : "
            f"{row['recall']:.4f}"
        )

        print(
            f"   F1-score  : "
            f"{row['f1_score']:.4f}"
        )

        print(
            f"   ROC-AUC   : "
            f"{row['roc_auc']:.4f}"
        )

        print()


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    comparison: pd.DataFrame,
) -> None:

    comparison.to_csv(
        OUTPUT_COMPARISON_FILE,
        index=False,
    )

    print("Saved final patient-level comparison:")
    print(OUTPUT_COMPARISON_FILE)


# ============================================================
# CREATE CHART
# ============================================================

def create_chart(
    comparison: pd.DataFrame,
) -> None:

    print_section(
        "CREATING PATIENT-LEVEL MODEL COMPARISON CHART"
    )

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    model_names = comparison["model"].tolist()

    x_positions = range(len(metrics))

    width = 0.35

    plt.figure(figsize=(12, 7))

    for index, (_, row) in enumerate(
        comparison.iterrows()
    ):

        values = [
            row[metric]
            for metric in metrics
        ]

        offsets = [
            x + (index - 0.5) * width
            for x in x_positions
        ]

        plt.bar(
            offsets,
            values,
            width=width,
            label=row["model"],
        )

    plt.xticks(
        list(x_positions),
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
        ],
    )

    plt.ylabel("Score")

    plt.title(
        "NeuroScreen - Final Patient-Level Model Comparison"
    )

    plt.ylim(0, 1.0)

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_CHART_FILE,
        dpi=200,
    )

    plt.close()

    print("Saved chart:")
    print(OUTPUT_CHART_FILE)


# ============================================================
# FINAL INTERPRETATION
# ============================================================

def print_final_interpretation(
    comparison: pd.DataFrame,
) -> None:

    print_section(
        "FINAL NEUROSCREEN MODEL SELECTION"
    )

    best_model = comparison.iloc[0]

    print(
        f"Selected model based on mean patient-level "
        f"metric score: {best_model['model']}"
    )

    print(
        f"Strategy : {best_model['strategy']}"
    )

    print(
        f"Accuracy : {best_model['accuracy']:.4f}"
    )

    print(
        f"Precision: {best_model['precision']:.4f}"
    )

    print(
        f"Recall   : {best_model['recall']:.4f}"
    )

    print(
        f"F1-score : {best_model['f1_score']:.4f}"
    )

    print(
        f"ROC-AUC  : {best_model['roc_auc']:.4f}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "This comparison is an ML research/prototype "
        "evaluation."
    )

    print(
        "It does not establish clinical diagnostic "
        "performance."
    )

    print(
        "The selected model should be treated as a "
        "screening/research component."
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print("NeuroScreen - Final Patient-Level Model Comparison")
    print()

    print_section("VALIDATING PROJECT PATHS")

    print(f"Project root:")
    print(PROJECT_ROOT)

    print()
    print("Results directory:")
    print(RESULTS_DIR)

    if not RESULTS_DIR.exists():
        raise FileNotFoundError(
            f"Results directory does not exist:\n{RESULTS_DIR}"
        )

    # --------------------------------------------------------
    # Create comparison
    # --------------------------------------------------------

    comparison = create_comparison()

    # --------------------------------------------------------
    # Display comparison
    # --------------------------------------------------------

    print_section(
        "FINAL PATIENT-LEVEL MODEL COMPARISON"
    )

    print_metric_table(
        comparison[
            [
                "rank",
                "model",
                "strategy",
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "mean_metric_score",
            ]
        ]
    )

    # --------------------------------------------------------
    # Winners
    # --------------------------------------------------------

    print_metric_winners(comparison)

    # --------------------------------------------------------
    # Ranking
    # --------------------------------------------------------

    print_final_ranking(comparison)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print_section("SAVING FINAL RESULTS")

    save_results(comparison)

    # --------------------------------------------------------
    # Chart
    # --------------------------------------------------------

    create_chart(comparison)

    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    print_final_interpretation(comparison)

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print_section(
        "PHASE 5.7 FINAL PATIENT-LEVEL COMPARISON COMPLETE"
    )

    print(
        "Random Forest and Baseline 1D CNN have been "
        "compared at patient level."
    )

    print()
    print(
        "Next phase:"
    )

    print(
        "Final model integration into the NeuroScreen backend."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except Exception as exc:

        print()
        print("=" * 70)
        print("ERROR")
        print("=" * 70)
        print(str(exc))

        sys.exit(1)