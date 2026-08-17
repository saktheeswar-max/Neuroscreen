"""
NeuroScreen - CNN Patient-Level Threshold Analysis

Phase 5.6

Purpose:
    Find an appropriate probability threshold for the baseline
    1D CNN using VALIDATION patients only.

    After selecting the threshold, the threshold is frozen and
    applied exactly once to the TEST patients.

Important:
    The TEST set is never used to select the threshold.

Input:
    ai/datasets/sequences/pads/train_sequences.npz
    ai/datasets/sequences/pads/validation_sequences.npz
    ai/datasets/sequences/pads/test_sequences.npz
    ai/datasets/sequences/pads/sequence_metadata.csv
    ai/models/baseline_cnn.keras

Outputs:
    ai/evaluation/results/cnn_patient_threshold_analysis.csv
    ai/evaluation/results/cnn_selected_threshold.csv
    ai/evaluation/results/cnn_threshold_test_metrics.csv
    ai/evaluation/results/cnn_threshold_test_confusion_matrix.csv
    ai/evaluation/results/cnn_threshold_test_predictions.csv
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
# PROJECT PATHS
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

# Candidate thresholds.
#
# These are evaluated ONLY on validation patients.

THRESHOLDS = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

# Primary threshold-selection metric.
#
# F1 balances precision and recall and is appropriate
# for the imbalanced Healthy/Parkinson's dataset.

PRIMARY_METRIC = "f1_score"


# ============================================================
# LOAD SEQUENCES
# ============================================================

def load_sequences(
    filename: str,
) -> tuple[np.ndarray, np.ndarray]:

    path = (
        SEQUENCE_DIR
        / filename
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Sequence file not found:\n{path}"
        )

    data = np.load(path)

    X = data["X"]
    y = data["y"]

    print(
        f"{filename}: "
        f"X={X.shape}, "
        f"y={y.shape}"
    )

    return X, y


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata() -> pd.DataFrame:

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Metadata file not found:\n"
            f"{METADATA_PATH}"
        )

    metadata = pd.read_csv(
        METADATA_PATH
    )

    print(
        f"Total metadata records: "
        f"{len(metadata)}"
    )

    required_columns = [
        "patient_id",
        "label",
        "split",
    ]

    missing = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing:

        raise ValueError(
            "Required metadata columns missing: "
            f"{missing}"
        )

    return metadata


# ============================================================
# FILTER SPLIT METADATA
# ============================================================

def get_split_metadata(
    metadata: pd.DataFrame,
    split_name: str,
    expected_count: int,
) -> pd.DataFrame:

    split_metadata = metadata[
        metadata["split"]
        .astype(str)
        .str.strip()
        .str.lower()
        == split_name.lower()
    ].copy()

    split_metadata = (
        split_metadata
        .reset_index(drop=True)
    )

    print(
        f"{split_name.capitalize()} metadata records: "
        f"{len(split_metadata)}"
    )

    print(
        f"{split_name.capitalize()} patients: "
        f"{split_metadata['patient_id'].nunique()}"
    )

    if len(split_metadata) != expected_count:

        raise ValueError(
            f"{split_name.capitalize()} metadata count "
            f"does not match sequence count.\n"
            f"Metadata: {len(split_metadata)}\n"
            f"Sequences: {expected_count}"
        )

    return split_metadata


# ============================================================
# VALIDATE LABEL ALIGNMENT
# ============================================================

def validate_label_alignment(
    metadata: pd.DataFrame,
    labels: np.ndarray,
    split_name: str,
) -> None:

    metadata_labels = (
        metadata["label"]
        .astype(int)
        .to_numpy()
    )

    sequence_labels = (
        labels
        .astype(int)
    )

    if not np.array_equal(
        metadata_labels,
        sequence_labels,
    ):

        raise ValueError(
            f"{split_name.capitalize()} metadata labels "
            "do not match sequence labels."
        )

    print(
        f"{split_name.capitalize()} label alignment: OK"
    )


# ============================================================
# VALIDATE PATIENT LABEL CONSISTENCY
# ============================================================

def validate_patient_labels(
    metadata: pd.DataFrame,
    split_name: str,
) -> None:

    inconsistent = []

    for patient_id, group in metadata.groupby(
        "patient_id"
    ):

        labels = (
            group["label"]
            .astype(int)
            .unique()
        )

        if len(labels) != 1:

            inconsistent.append(
                patient_id
            )

    if inconsistent:

        raise ValueError(
            f"{split_name.capitalize()} patients "
            "have inconsistent labels:\n"
            f"{inconsistent[:20]}"
        )

    print(
        f"{split_name.capitalize()} patient labels: OK"
    )


# ============================================================
# LOAD CNN MODEL
# ============================================================

def load_model() -> tf.keras.Model:

    print()
    print("=" * 70)
    print("LOADING BASELINE 1D CNN")
    print("=" * 70)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"CNN model not found:\n"
            f"{MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "CNN model loaded successfully."
    )

    return model


# ============================================================
# GENERATE PROBABILITIES
# ============================================================

def generate_probabilities(
    model: tf.keras.Model,
    X: np.ndarray,
    split_name: str,
) -> np.ndarray:

    print()
    print(
        f"Generating {split_name} predictions..."
    )

    probabilities = (
        model.predict(
            X,
            batch_size=BATCH_SIZE,
            verbose=1,
        )
        .reshape(-1)
    )

    if len(probabilities) != len(X):

        raise ValueError(
            f"{split_name.capitalize()} prediction "
            "count does not match sequence count."
        )

    if np.isnan(
        probabilities
    ).any():

        raise ValueError(
            f"NaN probabilities found in "
            f"{split_name} predictions."
        )

    if np.isinf(
        probabilities
    ).any():

        raise ValueError(
            f"Infinite probabilities found in "
            f"{split_name} predictions."
        )

    print(
        f"{split_name.capitalize()} predictions: "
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
# CREATE RECORDING DATAFRAME
# ============================================================

def create_recording_dataframe(
    metadata: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:

    df = metadata.copy()

    df = df.reset_index(
        drop=True
    )

    df["actual_label"] = (
        labels.astype(int)
    )

    df["prediction_probability"] = (
        probabilities.astype(float)
    )

    # At this stage we do NOT permanently assign
    # a prediction threshold.
    #
    # Thresholds will be tested later.

    return df


# ============================================================
# AGGREGATE TO PATIENT LEVEL
# ============================================================

def aggregate_patient_probabilities(
    recording_df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for patient_id, group in recording_df.groupby(
        "patient_id",
        sort=True,
    ):

        labels = (
            group[
                "actual_label"
            ]
            .astype(int)
            .unique()
        )

        if len(labels) != 1:

            raise ValueError(
                f"Patient {patient_id} has "
                "multiple true labels."
            )

        actual_label = int(
            labels[0]
        )

        average_probability = float(
            group[
                "prediction_probability"
            ]
            .mean()
        )

        rows.append(
            {
                "patient_id": patient_id,
                "actual_label": actual_label,
                "average_probability": average_probability,
                "recording_count": len(group),
            }
        )

    patient_df = pd.DataFrame(
        rows
    )

    return patient_df


# ============================================================
# EVALUATE ONE THRESHOLD
# ============================================================

def evaluate_threshold(
    patient_df: pd.DataFrame,
    threshold: float,
) -> dict:

    y_true = (
        patient_df[
            "actual_label"
        ]
        .astype(int)
        .to_numpy()
    )

    probabilities = (
        patient_df[
            "average_probability"
        ]
        .astype(float)
        .to_numpy()
    )

    y_pred = (
        probabilities >= threshold
    ).astype(int)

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

    # ROC-AUC does not depend on the classification
    # threshold, so it should remain constant.

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
    )

    tn, fp, fn, tp = (
        matrix.ravel()
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


# ============================================================
# VALIDATION THRESHOLD ANALYSIS
# ============================================================

def analyze_validation_thresholds(
    validation_patient_df: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("=" * 70)
    print(
        "VALIDATION PATIENT-LEVEL "
        "THRESHOLD ANALYSIS"
    )
    print("=" * 70)

    results = []

    for threshold in THRESHOLDS:

        result = evaluate_threshold(
            validation_patient_df,
            threshold,
        )

        results.append(
            result
        )

    results_df = pd.DataFrame(
        results
    )

    display_df = results_df[
        [
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1_score",
            "roc_auc",
        ]
    ].copy()

    print()
    print(
        "Validation threshold results:"
    )

    print(
        display_df.to_string(
            index=False,
            formatters={
                "threshold":
                    lambda x: f"{x:.2f}",
                "accuracy":
                    lambda x: f"{x:.4f}",
                "precision":
                    lambda x: f"{x:.4f}",
                "recall":
                    lambda x: f"{x:.4f}",
                "specificity":
                    lambda x: f"{x:.4f}",
                "f1_score":
                    lambda x: f"{x:.4f}",
                "roc_auc":
                    lambda x: f"{x:.4f}",
            },
        )
    )

    return results_df


# ============================================================
# SELECT BEST THRESHOLD
# ============================================================

def select_best_threshold(
    results_df: pd.DataFrame,
) -> tuple[float, pd.Series]:

    print()
    print("=" * 70)
    print("SELECTING VALIDATION THRESHOLD")
    print("=" * 70)

    # Primary criterion:
    # maximum F1-score.
    #
    # Tie-breaker:
    # higher specificity.
    #
    # Second tie-breaker:
    # higher recall.

    ranked = (
        results_df
        .sort_values(
            by=[
                "f1_score",
                "specificity",
                "recall",
            ],
            ascending=[
                False,
                False,
                False,
            ],
        )
        .reset_index(drop=True)
    )

    best_row = ranked.iloc[0]

    best_threshold = float(
        best_row["threshold"]
    )

    print()
    print(
        f"Selected validation threshold: "
        f"{best_threshold:.2f}"
    )

    print(
        f"Validation Accuracy : "
        f"{best_row['accuracy']:.4f}"
    )

    print(
        f"Validation Precision: "
        f"{best_row['precision']:.4f}"
    )

    print(
        f"Validation Recall   : "
        f"{best_row['recall']:.4f}"
    )

    print(
        f"Validation Specificity: "
        f"{best_row['specificity']:.4f}"
    )

    print(
        f"Validation F1-score : "
        f"{best_row['f1_score']:.4f}"
    )

    print(
        f"Validation ROC-AUC  : "
        f"{best_row['roc_auc']:.4f}"
    )

    return (
        best_threshold,
        best_row,
    )


# ============================================================
# APPLY THRESHOLD TO TEST PATIENTS
# ============================================================

def evaluate_test_threshold(
    test_patient_df: pd.DataFrame,
    threshold: float,
) -> tuple[dict, np.ndarray, pd.DataFrame]:

    print()
    print("=" * 70)
    print(
        f"FINAL TEST EVALUATION "
        f"AT THRESHOLD {threshold:.2f}"
    )
    print("=" * 70)

    test_df = (
        test_patient_df.copy()
    )

    test_df[
        "predicted_label"
    ] = (
        test_df[
            "average_probability"
        ]
        >= threshold
    ).astype(int)

    test_df[
        "predicted_condition"
    ] = np.where(
        test_df[
            "predicted_label"
        ]
        == 1,
        "Parkinson's",
        "Healthy",
    )

    test_df[
        "actual_condition"
    ] = np.where(
        test_df[
            "actual_label"
        ]
        == 1,
        "Parkinson's",
        "Healthy",
    )

    y_true = (
        test_df[
            "actual_label"
        ]
        .astype(int)
        .to_numpy()
    )

    y_pred = (
        test_df[
            "predicted_label"
        ]
        .astype(int)
        .to_numpy()
    )

    probabilities = (
        test_df[
            "average_probability"
        ]
        .astype(float)
        .to_numpy()
    )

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

    matrix = confusion_matrix(
        y_true,
        y_pred,
    )

    tn, fp, fn, tp = (
        matrix.ravel()
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    print()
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
        f"Specificity: {specificity:.4f}"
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

    print(
        "Test confusion matrix:"
    )

    print(
        matrix
    )

    metrics = {
        "model": "Baseline 1D CNN",
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "patients": len(test_df),
    }

    return (
        metrics,
        matrix,
        test_df,
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    validation_results: pd.DataFrame,
    selected_threshold: float,
    selected_validation_row: pd.Series,
    test_metrics: dict,
    test_matrix: np.ndarray,
    test_predictions: pd.DataFrame,
) -> None:

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Validation threshold results
    # --------------------------------------------------------

    validation_path = (
        RESULTS_DIR
        / "cnn_patient_threshold_analysis.csv"
    )

    validation_results.to_csv(
        validation_path,
        index=False,
    )

    # --------------------------------------------------------
    # Selected threshold
    # --------------------------------------------------------

    selected_data = {
        "model": [
            "Baseline 1D CNN"
        ],
        "selection_metric": [
            PRIMARY_METRIC
        ],
        "selected_threshold": [
            selected_threshold
        ],
        "validation_accuracy": [
            selected_validation_row[
                "accuracy"
            ]
        ],
        "validation_precision": [
            selected_validation_row[
                "precision"
            ]
        ],
        "validation_recall": [
            selected_validation_row[
                "recall"
            ]
        ],
        "validation_specificity": [
            selected_validation_row[
                "specificity"
            ]
        ],
        "validation_f1_score": [
            selected_validation_row[
                "f1_score"
            ]
        ],
        "validation_roc_auc": [
            selected_validation_row[
                "roc_auc"
            ]
        ],
    }

    selected_path = (
        RESULTS_DIR
        / "cnn_selected_threshold.csv"
    )

    pd.DataFrame(
        selected_data
    ).to_csv(
        selected_path,
        index=False,
    )

    # --------------------------------------------------------
    # Test metrics
    # --------------------------------------------------------

    test_metrics_path = (
        RESULTS_DIR
        / "cnn_threshold_test_metrics.csv"
    )

    pd.DataFrame(
        [test_metrics]
    ).to_csv(
        test_metrics_path,
        index=False,
    )

    # --------------------------------------------------------
    # Test confusion matrix
    # --------------------------------------------------------

    confusion_path = (
        RESULTS_DIR
        / "cnn_threshold_test_confusion_matrix.csv"
    )

    confusion_df = pd.DataFrame(
        test_matrix,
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
    # Test patient predictions
    # --------------------------------------------------------

    predictions_path = (
        RESULTS_DIR
        / "cnn_threshold_test_predictions.csv"
    )

    test_predictions.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # Display output paths
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SAVED CNN THRESHOLD ANALYSIS RESULTS")
    print("=" * 70)

    print()
    print(
        "Validation threshold analysis:"
    )

    print(
        validation_path
    )

    print()
    print(
        "Selected threshold:"
    )

    print(
        selected_path
    )

    print()
    print(
        "Final test metrics:"
    )

    print(
        test_metrics_path
    )

    print()
    print(
        "Test confusion matrix:"
    )

    print(
        confusion_path
    )

    print()
    print(
        "Test patient predictions:"
    )

    print(
        predictions_path
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

def final_sanity_checks(
    validation_patient_df: pd.DataFrame,
    test_patient_df: pd.DataFrame,
    test_predictions: pd.DataFrame,
) -> None:

    print()
    print("=" * 70)
    print("FINAL THRESHOLD ANALYSIS SANITY CHECKS")
    print("=" * 70)

    # --------------------------------------------------------
    # Patient counts
    # --------------------------------------------------------

    validation_patients = (
        validation_patient_df[
            "patient_id"
        ]
        .astype(str)
        .tolist()
    )

    test_patients = (
        test_patient_df[
            "patient_id"
        ]
        .astype(str)
        .tolist()
    )

    print(
        f"Validation patients: "
        f"{len(validation_patients)}"
    )

    print(
        f"Test patients: "
        f"{len(test_patients)}"
    )

    # --------------------------------------------------------
    # Patient leakage check
    # --------------------------------------------------------

    overlap = (
        set(validation_patients)
        &
        set(test_patients)
    )

    print(
        f"Validation/Test patient overlap: "
        f"{len(overlap)}"
    )

    if overlap:

        raise ValueError(
            "Validation/Test patient leakage detected:\n"
            f"{sorted(overlap)}"
        )

    print(
        "Validation/Test patient separation: PASSED"
    )

    # --------------------------------------------------------
    # Prediction count
    # --------------------------------------------------------

    if (
        len(test_predictions)
        != len(test_patient_df)
    ):

        raise ValueError(
            "Test prediction count does not "
            "match test patient count."
        )

    print(
        "Test prediction count: OK"
    )

    # --------------------------------------------------------
    # Check threshold validity
    # --------------------------------------------------------

    threshold_values = (
        test_predictions[
            "average_probability"
        ]
    )

    if (
        threshold_values
        .isna()
        .any()
    ):

        raise ValueError(
            "Missing test probabilities detected."
        )

    print(
        "Test probabilities: OK"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - "
        "CNN Patient-Level Threshold Analysis"
    )

    # ========================================================
    # VALIDATE MODEL
    # ========================================================

    print()
    print("=" * 70)
    print("VALIDATING INPUT FILES")
    print("=" * 70)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found:\n"
            f"{MODEL_PATH}"
        )

    print(
        f"OK - CNN model:\n"
        f"{MODEL_PATH}"
    )

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Metadata not found:\n"
            f"{METADATA_PATH}"
        )

    print(
        f"OK - Sequence metadata:\n"
        f"{METADATA_PATH}"
    )

    # ========================================================
    # LOAD VALIDATION DATA
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING VALIDATION DATA")
    print("=" * 70)

    X_validation, y_validation = (
        load_sequences(
            "validation_sequences.npz"
        )
    )

    # ========================================================
    # LOAD TEST DATA
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING TEST DATA")
    print("=" * 70)

    X_test, y_test = (
        load_sequences(
            "test_sequences.npz"
        )
    )

    # ========================================================
    # LOAD METADATA
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING SEQUENCE METADATA")
    print("=" * 70)

    metadata = load_metadata()

    # ========================================================
    # FILTER VALIDATION METADATA
    # ========================================================

    print()
    print("=" * 70)
    print("ALIGNING VALIDATION METADATA")
    print("=" * 70)

    validation_metadata = (
        get_split_metadata(
            metadata,
            "validation",
            len(X_validation),
        )
    )

    validate_label_alignment(
        validation_metadata,
        y_validation,
        "validation",
    )

    validate_patient_labels(
        validation_metadata,
        "validation",
    )

    # ========================================================
    # FILTER TEST METADATA
    # ========================================================

    print()
    print("=" * 70)
    print("ALIGNING TEST METADATA")
    print("=" * 70)

    test_metadata = (
        get_split_metadata(
            metadata,
            "test",
            len(X_test),
        )
    )

    validate_label_alignment(
        test_metadata,
        y_test,
        "test",
    )

    validate_patient_labels(
        test_metadata,
        "test",
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = load_model()

    # ========================================================
    # VALIDATION PREDICTIONS
    # ========================================================

    validation_probabilities = (
        generate_probabilities(
            model,
            X_validation,
            "validation",
        )
    )

    # ========================================================
    # TEST PREDICTIONS
    #
    # Important:
    # We generate them now but DO NOT use them
    # for threshold selection.
    # ========================================================

    test_probabilities = (
        generate_probabilities(
            model,
            X_test,
            "test",
        )
    )

    # ========================================================
    # CREATE RECORDING-LEVEL DATA
    # ========================================================

    validation_recording_df = (
        create_recording_dataframe(
            validation_metadata,
            y_validation,
            validation_probabilities,
        )
    )

    test_recording_df = (
        create_recording_dataframe(
            test_metadata,
            y_test,
            test_probabilities,
        )
    )

    # ========================================================
    # PATIENT-LEVEL AGGREGATION
    # ========================================================

    print()
    print("=" * 70)
    print(
        "CREATING PATIENT-LEVEL "
        "PROBABILITY DATA"
    )
    print("=" * 70)

    validation_patient_df = (
        aggregate_patient_probabilities(
            validation_recording_df
        )
    )

    test_patient_df = (
        aggregate_patient_probabilities(
            test_recording_df
        )
    )

    print(
        f"Validation patients: "
        f"{len(validation_patient_df)}"
    )

    print(
        f"Test patients: "
        f"{len(test_patient_df)}"
    )

    # ========================================================
    # VALIDATION THRESHOLD ANALYSIS
    # ========================================================

    validation_results = (
        analyze_validation_thresholds(
            validation_patient_df
        )
    )

    # ========================================================
    # SELECT BEST THRESHOLD
    # ========================================================

    (
        selected_threshold,
        selected_validation_row,
    ) = select_best_threshold(
        validation_results
    )

    # ========================================================
    # APPLY FROZEN THRESHOLD TO TEST
    # ========================================================

    (
        test_metrics,
        test_matrix,
        test_predictions,
    ) = evaluate_test_threshold(
        test_patient_df,
        selected_threshold,
    )

    # ========================================================
    # FINAL SANITY CHECKS
    # ========================================================

    final_sanity_checks(
        validation_patient_df,
        test_patient_df,
        test_predictions,
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    save_results(
        validation_results,
        selected_threshold,
        selected_validation_row,
        test_metrics,
        test_matrix,
        test_predictions,
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print(
        "PHASE 5.6 CNN THRESHOLD ANALYSIS COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        f"Selected threshold: "
        f"{selected_threshold:.2f}"
    )

    print()
    print(
        "FINAL TEST PERFORMANCE"
    )

    print(
        f"Accuracy    : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision   : "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"Recall      : "
        f"{test_metrics['recall']:.4f}"
    )

    print(
        f"Specificity : "
        f"{test_metrics['specificity']:.4f}"
    )

    print(
        f"F1-score    : "
        f"{test_metrics['f1_score']:.4f}"
    )

    print(
        f"ROC-AUC     : "
        f"{test_metrics['roc_auc']:.4f}"
    )

    print()
    print(
        "Test confusion matrix:"
    )

    print(
        test_matrix
    )

    print()
    print(
        "The threshold was selected using "
        "VALIDATION patients only."
    )

    print(
        "The TEST patients were evaluated "
        "only after the threshold was frozen."
    )

    print()
    print(
        "Next phase:"
    )

    print(
        "Final patient-level comparison "
        "between Random Forest and CNN."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()