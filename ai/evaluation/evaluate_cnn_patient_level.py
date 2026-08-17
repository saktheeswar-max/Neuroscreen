"""
NeuroScreen - CNN Patient-Level Evaluation

Phase 5.5

Purpose:
    Convert recording/window-level CNN predictions into
    patient-level predictions.

Strategies:
    1. Majority voting
    2. Average prediction probability

The evaluation is performed only on the held-out TEST patients.

Input:
    ai/datasets/sequences/pads/test_sequences.npz
    ai/datasets/sequences/pads/sequence_metadata.csv
    ai/models/baseline_cnn.keras

Outputs:
    ai/evaluation/results/cnn_recording_level_predictions.csv
    ai/evaluation/results/cnn_patient_level_predictions.csv
    ai/evaluation/results/cnn_patient_level_metrics.csv
    ai/evaluation/results/cnn_patient_level_confusion_matrix.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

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

SEQUENCE_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "sequences"
    / "pads"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "ai"
    / "models"
    / "baseline_cnn.keras"
)

METADATA_PATH = (
    SEQUENCE_DIR
    / "sequence_metadata.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
)


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 64

# Probability threshold:
# probability >= 0.50 -> Parkinson's
# probability < 0.50  -> Healthy
PATIENT_THRESHOLD = 0.50


# ============================================================
# LOAD TEST SEQUENCES
# ============================================================

def load_test_sequences() -> tuple[np.ndarray, np.ndarray]:

    print()
    print("=" * 70)
    print("LOADING TEST SEQUENCES")
    print("=" * 70)

    test_path = (
        SEQUENCE_DIR
        / "test_sequences.npz"
    )

    if not test_path.exists():

        raise FileNotFoundError(
            f"Test sequence file not found:\n"
            f"{test_path}"
        )

    data = np.load(test_path)

    X_test = data["X"]

    y_test = data["y"]

    print(
        f"Test sequences : {X_test.shape}"
    )

    print(
        f"Test labels    : {y_test.shape}"
    )

    return X_test, y_test


# ============================================================
# LOAD SEQUENCE METADATA
# ============================================================

def load_sequence_metadata() -> pd.DataFrame:

    print()
    print("=" * 70)
    print("LOADING SEQUENCE METADATA")
    print("=" * 70)

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Sequence metadata not found:\n"
            f"{METADATA_PATH}"
        )

    metadata = pd.read_csv(
        METADATA_PATH
    )

    print(
        f"Total metadata records: "
        f"{len(metadata)}"
    )

    print()
    print("Metadata columns:")

    for column in metadata.columns:

        print(
            f"  {column}"
        )

    return metadata


# ============================================================
# INSPECT METADATA
# ============================================================

def inspect_metadata(
    metadata: pd.DataFrame,
) -> None:

    required_columns = [
        "patient_id",
        "label",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:

        raise ValueError(
            "Required metadata columns are missing: "
            f"{missing_columns}"
        )

    print()
    print(
        "Patient count in metadata: "
        f"{metadata['patient_id'].nunique()}"
    )

    print()
    print("Label distribution:")

    print(
        metadata[
            "label"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )


# ============================================================
# ALIGN TEST METADATA
# ============================================================

def align_test_metadata(
    metadata: pd.DataFrame,
    number_of_test_sequences: int,
) -> pd.DataFrame:

    print()
    print("=" * 70)
    print("ALIGNING TEST METADATA")
    print("=" * 70)

    # IMPORTANT:
    #
    # sequence_metadata.csv contains metadata for
    # ALL sequences:
    #
    # Train       : 13888
    # Validation  : 2968
    # Test        : 3024
    #
    # Therefore we MUST filter using the "split"
    # column before evaluating the CNN.

    if "split" in metadata.columns:

        test_metadata = metadata[
            metadata["split"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "test"
        ].copy()

    elif "dataset_split" in metadata.columns:

        test_metadata = metadata[
            metadata["dataset_split"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "test"
        ].copy()

    else:

        # If there is no split column, only accept
        # metadata if it already contains exactly
        # the test records.

        if len(metadata) != number_of_test_sequences:

            raise ValueError(
                "The metadata file does not contain "
                "a 'split' column and its size does "
                "not match the test dataset.\n"
                f"Metadata records: {len(metadata)}\n"
                f"Test sequences: {number_of_test_sequences}"
            )

        test_metadata = metadata.copy()

    # Reset index after filtering.

    test_metadata = (
        test_metadata
        .reset_index(drop=True)
    )

    print(
        f"Test metadata records: "
        f"{len(test_metadata)}"
    )

    print(
        f"Unique test patients: "
        f"{test_metadata['patient_id'].nunique()}"
    )

    # Critical validation.

    if len(test_metadata) != number_of_test_sequences:

        raise ValueError(
            "Test metadata count does not match "
            "test sequence count.\n"
            f"Metadata test records: "
            f"{len(test_metadata)}\n"
            f"Test sequences: "
            f"{number_of_test_sequences}"
        )

    print(
        "Test metadata and test sequence counts: OK"
    )

    return test_metadata


# ============================================================
# VALIDATE PATIENT GROUPING
# ============================================================

def validate_patient_grouping(
    metadata: pd.DataFrame,
    y_test: np.ndarray,
) -> None:

    print()
    print("=" * 70)
    print("PATIENT-LEVEL DATA VALIDATION")
    print("=" * 70)

    if len(metadata) != len(y_test):

        raise ValueError(
            "Metadata and test labels have "
            "different lengths."
        )

    # --------------------------------------------------------
    # Check that each patient has only one true label
    # --------------------------------------------------------

    inconsistent_patients = []

    for patient_id, group in metadata.groupby(
        "patient_id"
    ):

        labels = (
            group[
                "label"
            ]
            .astype(int)
            .unique()
        )

        if len(labels) != 1:

            inconsistent_patients.append(
                patient_id
            )

    if inconsistent_patients:

        raise ValueError(
            "Patients with inconsistent labels: "
            f"{inconsistent_patients[:10]}"
        )

    # --------------------------------------------------------
    # Verify metadata labels match NPZ labels
    # --------------------------------------------------------

    metadata_labels = (
        metadata[
            "label"
        ]
        .astype(int)
        .to_numpy()
    )

    if not np.array_equal(
        metadata_labels,
        y_test.astype(int),
    ):

        raise ValueError(
            "Metadata labels do not match "
            "the labels stored in "
            "test_sequences.npz."
        )

    print(
        "Metadata/test labels: OK"
    )

    print(
        "Patient label consistency: OK"
    )

    print(
        f"Test patients: "
        f"{metadata['patient_id'].nunique()}"
    )


# ============================================================
# GENERATE CNN PREDICTIONS
# ============================================================

def generate_predictions(
    model: tf.keras.Model,
    X_test: np.ndarray,
) -> np.ndarray:

    print()
    print("=" * 70)
    print("GENERATING CNN TEST PREDICTIONS")
    print("=" * 70)

    probabilities = (
        model.predict(
            X_test,
            batch_size=BATCH_SIZE,
            verbose=1,
        )
        .reshape(-1)
    )

    if len(probabilities) != len(X_test):

        raise ValueError(
            "Prediction count does not match "
            "test sequence count."
        )

    if np.isnan(
        probabilities
    ).any():

        raise ValueError(
            "NaN prediction probabilities detected."
        )

    if np.isinf(
        probabilities
    ).any():

        raise ValueError(
            "Infinite prediction probabilities detected."
        )

    print()
    print(
        f"Predictions generated: "
        f"{len(probabilities)}"
    )

    print(
        f"Minimum probability: "
        f"{probabilities.min():.4f}"
    )

    print(
        f"Maximum probability: "
        f"{probabilities.max():.4f}"
    )

    return probabilities


# ============================================================
# CREATE RECORDING-LEVEL PREDICTIONS
# ============================================================

def create_recording_predictions(
    metadata: pd.DataFrame,
    y_test: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:

    recording_df = metadata[
        [
            "patient_id",
            "label",
        ]
    ].copy()

    recording_df[
        "actual_label"
    ] = y_test.astype(int)

    recording_df[
        "prediction_probability"
    ] = probabilities

    recording_df[
        "predicted_label"
    ] = (
        probabilities
        >= PATIENT_THRESHOLD
    ).astype(int)

    recording_df[
        "predicted_condition"
    ] = np.where(
        recording_df[
            "predicted_label"
        ]
        == 1,
        "Parkinson's",
        "Healthy",
    )

    recording_df[
        "actual_condition"
    ] = np.where(
        recording_df[
            "actual_label"
        ]
        == 1,
        "Parkinson's",
        "Healthy",
    )

    return recording_df


# ============================================================
# PATIENT-LEVEL MAJORITY VOTING
# ============================================================

def create_majority_vote_predictions(
    recording_df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for patient_id, group in recording_df.groupby(
        "patient_id",
        sort=True,
    ):

        actual_label = int(
            group[
                "actual_label"
            ].iloc[0]
        )

        predicted_labels = (
            group[
                "predicted_label"
            ]
            .astype(int)
        )

        healthy_votes = int(
            np.sum(
                predicted_labels == 0
            )
        )

        parkinsons_votes = int(
            np.sum(
                predicted_labels == 1
            )
        )

        # In the event of a tie,
        # classify as Parkinson's.
        #
        # This is conservative for a screening system.

        if (
            parkinsons_votes
            >= healthy_votes
        ):

            patient_prediction = 1

        else:

            patient_prediction = 0

        rows.append(
            {
                "patient_id": patient_id,
                "actual_label": actual_label,
                "predicted_label": patient_prediction,
                "recording_count": len(group),
                "healthy_votes": healthy_votes,
                "parkinsons_votes": parkinsons_votes,
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# PATIENT-LEVEL AVERAGE PROBABILITY
# ============================================================

def create_average_probability_predictions(
    recording_df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for patient_id, group in recording_df.groupby(
        "patient_id",
        sort=True,
    ):

        actual_label = int(
            group[
                "actual_label"
            ].iloc[0]
        )

        average_probability = float(
            group[
                "prediction_probability"
            ].mean()
        )

        patient_prediction = int(
            average_probability
            >= PATIENT_THRESHOLD
        )

        rows.append(
            {
                "patient_id": patient_id,
                "actual_label": actual_label,
                "predicted_label": patient_prediction,
                "recording_count": len(group),
                "average_probability": average_probability,
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# EVALUATE PATIENT-LEVEL STRATEGY
# ============================================================

def evaluate_patient_strategy(
    patient_df: pd.DataFrame,
    strategy_name: str,
    probability_column: str | None = None,
) -> tuple[dict, np.ndarray]:

    y_true = (
        patient_df[
            "actual_label"
        ]
        .astype(int)
        .to_numpy()
    )

    y_pred = (
        patient_df[
            "predicted_label"
        ]
        .astype(int)
        .to_numpy()
    )

    # --------------------------------------------------------
    # Standard classification metrics
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    if probability_column is not None:

        probabilities = (
            patient_df[
                probability_column
            ]
            .astype(float)
            .to_numpy()
        )

        roc_auc = roc_auc_score(
            y_true,
            probabilities,
        )

    else:

        # Majority voting does not produce a continuous
        # probability score, so use the binary prediction
        # as the ROC-AUC input.

        roc_auc = roc_auc_score(
            y_true,
            y_pred,
        )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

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

    matrix = confusion_matrix(
        y_true,
        y_pred,
    )

    print(
        "Confusion Matrix:"
    )

    print(matrix)

    metrics = {
        "model": "Baseline 1D CNN",
        "strategy": strategy_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
    }

    return metrics, matrix


# ============================================================
# PATIENT-LEVEL SANITY CHECKS
# ============================================================

def patient_level_sanity_checks(
    majority_df: pd.DataFrame,
    average_df: pd.DataFrame,
) -> None:

    print()
    print("=" * 70)
    print("PATIENT-LEVEL SANITY CHECKS")
    print("=" * 70)

    # --------------------------------------------------------
    # Same patient set
    # --------------------------------------------------------

    majority_patients = (
        majority_df[
            "patient_id"
        ]
        .astype(str)
        .tolist()
    )

    average_patients = (
        average_df[
            "patient_id"
        ]
        .astype(str)
        .tolist()
    )

    if majority_patients != average_patients:

        raise ValueError(
            "Patient ordering differs between "
            "evaluation strategies."
        )

    # --------------------------------------------------------
    # Recording count statistics
    # --------------------------------------------------------

    recording_counts = (
        majority_df[
            "recording_count"
        ]
    )

    print(
        f"Patients evaluated: "
        f"{len(majority_df)}"
    )

    print(
        f"Minimum recordings/patient: "
        f"{recording_counts.min()}"
    )

    print(
        f"Maximum recordings/patient: "
        f"{recording_counts.max()}"
    )

    print(
        f"Average recordings/patient: "
        f"{recording_counts.mean():.2f}"
    )

    # --------------------------------------------------------
    # Missing label check
    # --------------------------------------------------------

    if (
        majority_df[
            "actual_label"
        ]
        .isna()
        .any()
    ):

        raise ValueError(
            "Missing patient labels detected."
        )

    print(
        "Patient labels: OK"
    )

    # --------------------------------------------------------
    # Check whether both strategies contain
    # exactly the same patients
    # --------------------------------------------------------

    if set(
        majority_df["patient_id"]
    ) != set(
        average_df["patient_id"]
    ):

        raise ValueError(
            "Majority voting and average probability "
            "contain different patient sets."
        )

    print(
        "Patient set consistency: OK"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    recording_df: pd.DataFrame,
    majority_df: pd.DataFrame,
    average_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    best_matrix: np.ndarray,
) -> None:

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Recording-level predictions
    # --------------------------------------------------------

    recording_path = (
        RESULTS_DIR
        / "cnn_recording_level_predictions.csv"
    )

    recording_df.to_csv(
        recording_path,
        index=False,
    )

    # --------------------------------------------------------
    # Patient-level predictions
    # --------------------------------------------------------

    patient_predictions = (
        majority_df.merge(
            average_df[
                [
                    "patient_id",
                    "average_probability",
                ]
            ],
            on="patient_id",
            how="left",
        )
    )

    patient_predictions_path = (
        RESULTS_DIR
        / "cnn_patient_level_predictions.csv"
    )

    patient_predictions.to_csv(
        patient_predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics_path = (
        RESULTS_DIR
        / "cnn_patient_level_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    # --------------------------------------------------------
    # Best confusion matrix
    # --------------------------------------------------------

    confusion_path = (
        RESULTS_DIR
        / "cnn_patient_level_confusion_matrix.csv"
    )

    confusion_df = pd.DataFrame(
        best_matrix,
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
        confusion_path
    )

    # --------------------------------------------------------
    # Display saved files
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SAVED PATIENT-LEVEL CNN RESULTS")
    print("=" * 70)

    print(
        "Recording predictions:"
    )

    print(
        recording_path
    )

    print()
    print(
        "Patient predictions:"
    )

    print(
        patient_predictions_path
    )

    print()
    print(
        "Metrics:"
    )

    print(
        metrics_path
    )

    print()
    print(
        "Confusion matrix:"
    )

    print(
        confusion_path
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - "
        "CNN Patient-Level Evaluation"
    )

    # ========================================================
    # VALIDATE MODEL
    # ========================================================

    print()
    print("=" * 70)
    print("VALIDATING CNN MODEL")
    print("=" * 70)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"CNN model not found:\n"
            f"{MODEL_PATH}"
        )

    print(
        f"OK - Model:\n"
        f"{MODEL_PATH}"
    )

    # ========================================================
    # LOAD TEST DATA
    # ========================================================

    X_test, y_test = (
        load_test_sequences()
    )

    # ========================================================
    # LOAD METADATA
    # ========================================================

    metadata = (
        load_sequence_metadata()
    )

    inspect_metadata(
        metadata
    )

    # ========================================================
    # FILTER TEST METADATA
    # ========================================================

    test_metadata = (
        align_test_metadata(
            metadata,
            len(X_test),
        )
    )

    # ========================================================
    # VALIDATE TEST DATA
    # ========================================================

    validate_patient_grouping(
        test_metadata,
        y_test,
    )

    # ========================================================
    # LOAD CNN MODEL
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING BASELINE 1D CNN")
    print("=" * 70)

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "CNN model loaded successfully."
    )

    # ========================================================
    # GENERATE CNN PREDICTIONS
    # ========================================================

    probabilities = (
        generate_predictions(
            model,
            X_test,
        )
    )

    # ========================================================
    # RECORDING-LEVEL PREDICTIONS
    # ========================================================

    recording_df = (
        create_recording_predictions(
            test_metadata,
            y_test,
            probabilities,
        )
    )

    # ========================================================
    # PATIENT-LEVEL AGGREGATION
    # ========================================================

    print()
    print("=" * 70)
    print("CREATING PATIENT-LEVEL PREDICTIONS")
    print("=" * 70)

    majority_df = (
        create_majority_vote_predictions(
            recording_df
        )
    )

    average_df = (
        create_average_probability_predictions(
            recording_df
        )
    )

    print(
        f"Patients evaluated: "
        f"{len(majority_df)}"
    )

    # ========================================================
    # MAJORITY VOTING
    # ========================================================

    (
        majority_metrics,
        majority_matrix,
    ) = evaluate_patient_strategy(
        majority_df,
        "Patient Majority Voting",
    )

    # ========================================================
    # AVERAGE PROBABILITY
    # ========================================================

    (
        average_metrics,
        average_matrix,
    ) = evaluate_patient_strategy(
        average_df,
        "Patient Average Probability",
        probability_column=(
            "average_probability"
        ),
    )

    # ========================================================
    # COMPARE STRATEGIES
    # ========================================================

    metrics_df = pd.DataFrame(
        [
            majority_metrics,
            average_metrics,
        ]
    )

    print()
    print("=" * 70)
    print(
        "PATIENT-LEVEL CNN STRATEGY COMPARISON"
    )
    print("=" * 70)

    display_df = metrics_df.copy()

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    for column in metric_columns:

        display_df[column] = (
            display_df[column]
            .map(
                lambda value:
                f"{value:.4f}"
            )
        )

    print(
        display_df.to_string(
            index=False
        )
    )

    # ========================================================
    # SELECT BEST STRATEGY
    # ========================================================

    # F1-score is used as the primary selection metric
    # because the dataset is imbalanced.

    best_index = (
        metrics_df[
            "f1_score"
        ]
        .idxmax()
    )

    best_strategy = (
        metrics_df.loc[
            best_index,
            "strategy",
        ]
    )

    if (
        best_strategy
        == "Patient Majority Voting"
    ):

        best_matrix = (
            majority_matrix
        )

    else:

        best_matrix = (
            average_matrix
        )

    print()
    print(
        f"Best patient-level strategy "
        f"by F1-score: "
        f"{best_strategy}"
    )

    # ========================================================
    # SANITY CHECKS
    # ========================================================

    patient_level_sanity_checks(
        majority_df,
        average_df,
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    save_results(
        recording_df,
        majority_df,
        average_df,
        metrics_df,
        best_matrix,
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print(
        "PHASE 5.5 CNN PATIENT-LEVEL "
        "EVALUATION COMPLETE"
    )
    print("=" * 70)

    best_row = (
        metrics_df.loc[
            best_index
        ]
    )

    print()
    print(
        f"Best strategy: "
        f"{best_strategy}"
    )

    print(
        f"Patient Accuracy : "
        f"{best_row['accuracy']:.4f}"
    )

    print(
        f"Patient Precision: "
        f"{best_row['precision']:.4f}"
    )

    print(
        f"Patient Recall   : "
        f"{best_row['recall']:.4f}"
    )

    print(
        f"Patient F1-score : "
        f"{best_row['f1_score']:.4f}"
    )

    print(
        f"Patient ROC-AUC  : "
        f"{best_row['roc_auc']:.4f}"
    )

    print()
    print(
        "Next phase:"
    )

    print(
        "Compare Random Forest and CNN "
        "at patient level."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()