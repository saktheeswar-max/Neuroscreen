"""
NeuroScreen - Patient-Level Baseline Evaluation

Phase 4.2

Purpose:
    Convert recording-level Random Forest predictions into
    patient-level predictions.

Each PADS patient has multiple recordings:
    11 assessment tasks x 2 wrist locations = 22 recordings.

This script evaluates two aggregation strategies:

1. Majority Voting
2. Average Parkinson's Probability

Input:
    ai/evaluation/results/baseline_test_predictions.csv

Output:
    ai/evaluation/results/
        patient_level_predictions.csv
        patient_level_metrics.csv
        patient_level_confusion_matrix.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
)

INPUT_FILE = (
    RESULTS_DIR
    / "baseline_test_predictions.csv"
)

PATIENT_OUTPUT_FILE = (
    RESULTS_DIR
    / "patient_level_predictions.csv"
)

METRICS_OUTPUT_FILE = (
    RESULTS_DIR
    / "patient_level_metrics.csv"
)

CONFUSION_OUTPUT_FILE = (
    RESULTS_DIR
    / "patient_level_confusion_matrix.csv"
)


# ============================================================
# HELPERS
# ============================================================

def print_section(title: str) -> None:
    """Print a formatted section heading."""

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_predictions() -> pd.DataFrame:
    """Load recording-level test predictions."""

    print_section(
        "LOADING RECORDING-LEVEL PREDICTIONS"
    )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found:\n{INPUT_FILE}"
        )

    dataframe = pd.read_csv(INPUT_FILE)

    if dataframe.empty:
        raise ValueError(
            "Prediction file is empty."
        )

    required_columns = {
        "patient_id",
        "condition",
        "label",
        "task",
        "wrist",
        "predicted_label",
        "predicted_condition",
        "prediction_probability",
    }

    missing_columns = (
        required_columns
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    print(
        f"Recording predictions: {len(dataframe)}"
    )

    print(
        f"Unique patients: "
        f"{dataframe['patient_id'].nunique()}"
    )

    return dataframe


# ============================================================
# PATIENT-LEVEL AGGREGATION
# ============================================================

def aggregate_patient_predictions(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert recording-level predictions into one row per patient.

    Majority voting:
        If at least 50% of recordings predict Parkinson's,
        patient prediction = Parkinson's.

    Probability method:
        Average the Parkinson's probability across recordings.
        If the average is >= 0.5,
        patient prediction = Parkinson's.
    """

    print_section(
        "CREATING PATIENT-LEVEL PREDICTIONS"
    )

    patient_rows = []

    grouped = dataframe.groupby(
        "patient_id"
    )

    for patient_id, group in grouped:

        # ----------------------------------------------------
        # Ground truth
        # ----------------------------------------------------

        true_labels = group[
            "label"
        ].unique()

        if len(true_labels) != 1:
            raise ValueError(
                f"Patient {patient_id} has "
                "multiple ground-truth labels."
            )

        true_label = int(
            true_labels[0]
        )

        condition_values = group[
            "condition"
        ].unique()

        true_condition = str(
            condition_values[0]
        )

        # ----------------------------------------------------
        # Recording predictions
        # ----------------------------------------------------

        predicted_labels = (
            group["predicted_label"]
            .astype(int)
        )

        prediction_probability = (
            group["prediction_probability"]
            .astype(float)
        )

        # ----------------------------------------------------
        # Majority voting
        # ----------------------------------------------------

        parkinson_predictions = int(
            (predicted_labels == 1).sum()
        )

        healthy_predictions = int(
            (predicted_labels == 0).sum()
        )

        total_recordings = len(group)

        parkinson_vote_ratio = (
            parkinson_predictions
            / total_recordings
        )

        majority_prediction = int(
            parkinson_vote_ratio >= 0.5
        )

        # ----------------------------------------------------
        # Average probability
        # ----------------------------------------------------

        average_probability = float(
            prediction_probability.mean()
        )

        probability_prediction = int(
            average_probability >= 0.5
        )

        # ----------------------------------------------------
        # Additional statistics
        # ----------------------------------------------------

        task_count = group[
            "task"
        ].nunique()

        wrist_count = group[
            "wrist"
        ].nunique()

        patient_rows.append(
            {
                "patient_id": patient_id,
                "condition": true_condition,
                "true_label": true_label,
                "recording_count": total_recordings,
                "healthy_votes": healthy_predictions,
                "parkinson_votes": parkinson_predictions,
                "parkinson_vote_ratio": (
                    parkinson_vote_ratio
                ),
                "majority_prediction": (
                    majority_prediction
                ),
                "average_probability": (
                    average_probability
                ),
                "probability_prediction": (
                    probability_prediction
                ),
                "task_count": task_count,
                "wrist_count": wrist_count,
            }
        )

    patient_df = pd.DataFrame(
        patient_rows
    )

    print(
        f"Patients evaluated: "
        f"{len(patient_df)}"
    )

    print()
    print(
        "Recording count per patient:"
    )

    print(
        patient_df["recording_count"].describe()
    )

    return patient_df


# ============================================================
# EVALUATION
# ============================================================

def evaluate_strategy(
    y_true: pd.Series,
    y_pred: pd.Series,
    probabilities: pd.Series,
    strategy_name: str,
) -> dict[str, float]:
    """Calculate classification metrics."""

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    print()
    print(
        f"----- {strategy_name} -----"
    )

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1-score : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {roc_auc:.4f}"
    )

    print()
    print(
        "Classification report:"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Healthy",
                "Parkinson's",
            ],
            zero_division=0,
        )
    )

    return {
        "strategy": strategy_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
    }


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - Patient-Level Evaluation"
    )

    # --------------------------------------------------------
    # Load recording predictions
    # --------------------------------------------------------

    predictions_df = load_predictions()

    # --------------------------------------------------------
    # Aggregate recordings by patient
    # --------------------------------------------------------

    patient_df = aggregate_patient_predictions(
        predictions_df
    )

    # --------------------------------------------------------
    # Ground truth
    # --------------------------------------------------------

    y_true = patient_df[
        "true_label"
    ]

    # --------------------------------------------------------
    # Majority voting
    # --------------------------------------------------------

    majority_metrics = evaluate_strategy(
        y_true,
        patient_df["majority_prediction"],
        patient_df["parkinson_vote_ratio"],
        "Patient Majority Voting",
    )

    # --------------------------------------------------------
    # Average probability
    # --------------------------------------------------------

    probability_metrics = evaluate_strategy(
        y_true,
        patient_df["probability_prediction"],
        patient_df["average_probability"],
        "Patient Average Probability",
    )

    # --------------------------------------------------------
    # Compare strategies
    # --------------------------------------------------------

    print_section(
        "PATIENT-LEVEL STRATEGY COMPARISON"
    )

    metrics_df = pd.DataFrame(
        [
            majority_metrics,
            probability_metrics,
        ]
    )

    print(
        metrics_df.to_string(index=False)
    )

    # --------------------------------------------------------
    # Select best strategy using F1
    # --------------------------------------------------------

    best_strategy = (
        metrics_df
        .sort_values(
            "f1_score",
            ascending=False,
        )
        .iloc[0]["strategy"]
    )

    print()
    print(
        f"Best patient-level strategy: "
        f"{best_strategy}"
    )

    # --------------------------------------------------------
    # Save patient-level predictions
    # --------------------------------------------------------

    patient_df.to_csv(
        PATIENT_OUTPUT_FILE,
        index=False,
    )

    print()
    print(
        f"Saved patient predictions:\n"
        f"{PATIENT_OUTPUT_FILE}"
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics_df.to_csv(
        METRICS_OUTPUT_FILE,
        index=False,
    )

    print(
        f"Saved metrics:\n"
        f"{METRICS_OUTPUT_FILE}"
    )

    # --------------------------------------------------------
    # Best strategy confusion matrix
    # --------------------------------------------------------

    if best_strategy == "Patient Majority Voting":

        best_predictions = patient_df[
            "majority_prediction"
        ]

    else:

        best_predictions = patient_df[
            "probability_prediction"
        ]

    matrix = confusion_matrix(
        y_true,
        best_predictions,
    )

    print()
    print(
        "Best strategy confusion matrix:"
    )

    print(matrix)

    confusion_df = pd.DataFrame(
        matrix,
        index=[
            "Actual Healthy",
            "Actual Parkinson's",
        ],
        columns=[
            "Predicted Healthy",
            "Predicted Parkinson's",
        ],
    )

    confusion_df.to_csv(
        CONFUSION_OUTPUT_FILE
    )

    print()
    print(
        f"Saved confusion matrix:\n"
        f"{CONFUSION_OUTPUT_FILE}"
    )

    # --------------------------------------------------------
    # Sanity checks
    # --------------------------------------------------------

    print_section(
        "PATIENT-LEVEL SANITY CHECKS"
    )

    total_patients = len(
        patient_df
    )

    exactly_22 = int(
        (
            patient_df["recording_count"]
            == 22
        ).sum()
    )

    fewer_than_22 = int(
        (
            patient_df["recording_count"]
            < 22
        ).sum()
    )

    more_than_22 = int(
        (
            patient_df["recording_count"]
            > 22
        ).sum()
    )

    print(
        f"Patients: {total_patients}"
    )

    print(
        f"Patients with exactly 22 recordings: "
        f"{exactly_22}"
    )

    print(
        f"Patients with fewer than 22 recordings: "
        f"{fewer_than_22}"
    )

    print(
        f"Patients with more than 22 recordings: "
        f"{more_than_22}"
    )

    # --------------------------------------------------------
    # Final completion message
    # --------------------------------------------------------

    print_section(
        "PHASE 4.2 PATIENT-LEVEL EVALUATION COMPLETE"
    )

    print(
        "Recording-level predictions have been "
        "aggregated into patient-level predictions."
    )

    print()
    print(
        "Next:"
    )

    print(
        "Feature importance and baseline analysis."
    )


if __name__ == "__main__":
    main()