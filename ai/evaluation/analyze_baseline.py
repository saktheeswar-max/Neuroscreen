"""
NeuroScreen - Baseline Analysis

Phase 4.4

Experiments:
    1. Age Ablation
    2. Validation Threshold Analysis

Purpose:
    A. Determine whether the Random Forest depends heavily on age.
    B. Find a better classification threshold using VALIDATION data.
    C. Evaluate the selected threshold once on the TEST data.

Important:
    The test set is NOT used to select the threshold.

Input:
    ai/datasets/processed/pads/train.csv
    ai/datasets/processed/pads/validation.csv
    ai/datasets/processed/pads/test.csv

Output:
    ai/evaluation/results/
        age_ablation_metrics.csv
        threshold_analysis.csv
        final_threshold_test_metrics.csv
        final_threshold_confusion_matrix.csv
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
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

DATA_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "processed"
    / "pads"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "ai"
    / "models"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
)

BASELINE_MODEL_PATH = (
    MODEL_DIR
    / "baseline_random_forest.joblib"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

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

# Thresholds to investigate.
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


# ============================================================
# HELPERS
# ============================================================

def print_section(title: str) -> None:
    """Print a formatted section heading."""

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def load_dataset(filename: str) -> pd.DataFrame:
    """Load one processed dataset."""

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{path}"
        )

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(
            f"Dataset is empty:\n{path}"
        )

    print(
        f"Loaded {filename}: "
        f"{len(dataframe)} recordings"
    )

    return dataframe


def prepare_features(
    dataframe: pd.DataFrame,
    remove_age: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare numerical features.

    remove_age=True removes the age feature for the
    age-ablation experiment.
    """

    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Missing target column: "
            f"{TARGET_COLUMN}"
        )

    y = dataframe[
        TARGET_COLUMN
    ].astype(int)

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in NON_FEATURE_COLUMNS
    ]

    X = dataframe[
        feature_columns
    ].select_dtypes(
        include=[np.number]
    ).copy()

    if remove_age and "age" in X.columns:
        X = X.drop(
            columns=["age"]
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X = X.fillna(0.0)

    return X, y


def calculate_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Calculate classification metrics for a threshold."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_true,
            predictions,
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
    }


# ============================================================
# EXPERIMENT 1
# AGE ABLATION
# ============================================================

def run_age_ablation(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare Random Forest with age vs without age.

    The original baseline model remains untouched.
    """

    print_section(
        "EXPERIMENT 1 - AGE ABLATION"
    )

    print(
        "Training two Random Forest models:"
    )

    print(
        "  Model A: Sensor features + age"
    )

    print(
        "  Model B: Sensor features WITHOUT age"
    )

    # --------------------------------------------------------
    # Prepare datasets WITH age
    # --------------------------------------------------------

    X_train_with_age, y_train = (
        prepare_features(
            train_df,
            remove_age=False,
        )
    )

    X_validation_with_age, y_validation = (
        prepare_features(
            validation_df,
            remove_age=False,
        )
    )

    X_test_with_age, y_test = (
        prepare_features(
            test_df,
            remove_age=False,
        )
    )

    # --------------------------------------------------------
    # Prepare datasets WITHOUT age
    # --------------------------------------------------------

    X_train_without_age, _ = (
        prepare_features(
            train_df,
            remove_age=True,
        )
    )

    X_validation_without_age, _ = (
        prepare_features(
            validation_df,
            remove_age=True,
        )
    )

    X_test_without_age, _ = (
        prepare_features(
            test_df,
            remove_age=True,
        )
    )

    print()
    print(
        f"Features with age: "
        f"{X_train_with_age.shape[1]}"
    )

    print(
        f"Features without age: "
        f"{X_train_without_age.shape[1]}"
    )

    # --------------------------------------------------------
    # Train model WITH age
    # --------------------------------------------------------

    print()
    print(
        "Training model WITH age..."
    )

    model_with_age = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model_with_age.fit(
        X_train_with_age,
        y_train,
    )

    validation_probability_with_age = (
        model_with_age.predict_proba(
            X_validation_with_age
        )[:, 1]
    )

    test_probability_with_age = (
        model_with_age.predict_proba(
            X_test_with_age
        )[:, 1]
    )

    # --------------------------------------------------------
    # Train model WITHOUT age
    # --------------------------------------------------------

    print(
        "Training model WITHOUT age..."
    )

    model_without_age = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model_without_age.fit(
        X_train_without_age,
        y_train,
    )

    validation_probability_without_age = (
        model_without_age.predict_proba(
            X_validation_without_age
        )[:, 1]
    )

    test_probability_without_age = (
        model_without_age.predict_proba(
            X_test_without_age
        )[:, 1]
    )

    # --------------------------------------------------------
    # Evaluate both models
    # --------------------------------------------------------

    results = []

    for (
        model_name,
        validation_probabilities,
        test_probabilities,
    ) in [
        (
            "With Age",
            validation_probability_with_age,
            test_probability_with_age,
        ),
        (
            "Without Age",
            validation_probability_without_age,
            test_probability_without_age,
        ),
    ]:

        # Validation at standard 0.50 threshold.
        validation_predictions = (
            validation_probabilities >= 0.50
        ).astype(int)

        # Test at standard 0.50 threshold.
        test_predictions = (
            test_probabilities >= 0.50
        ).astype(int)

        results.append(
            {
                "model": model_name,

                "validation_accuracy":
                    accuracy_score(
                        y_validation,
                        validation_predictions,
                    ),

                "validation_precision":
                    precision_score(
                        y_validation,
                        validation_predictions,
                        zero_division=0,
                    ),

                "validation_recall":
                    recall_score(
                        y_validation,
                        validation_predictions,
                        zero_division=0,
                    ),

                "validation_f1":
                    f1_score(
                        y_validation,
                        validation_predictions,
                        zero_division=0,
                    ),

                "validation_roc_auc":
                    roc_auc_score(
                        y_validation,
                        validation_probabilities,
                    ),

                "test_accuracy":
                    accuracy_score(
                        y_test,
                        test_predictions,
                    ),

                "test_precision":
                    precision_score(
                        y_test,
                        test_predictions,
                        zero_division=0,
                    ),

                "test_recall":
                    recall_score(
                        y_test,
                        test_predictions,
                        zero_division=0,
                    ),

                "test_f1":
                    f1_score(
                        y_test,
                        test_predictions,
                        zero_division=0,
                    ),

                "test_roc_auc":
                    roc_auc_score(
                        y_test,
                        test_probabilities,
                    ),
            }
        )

    results_df = pd.DataFrame(
        results
    )

    print()
    print(
        "Age Ablation Results:"
    )

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_path = (
        RESULTS_DIR
        / "age_ablation_metrics.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print()
    print(
        f"Saved age ablation results:\n"
        f"{output_path}"
    )

    # --------------------------------------------------------
    # Save the sensor-only model
    #
    # This is useful for later experiments if it performs
    # competitively.
    # --------------------------------------------------------

    sensor_only_model_path = (
        MODEL_DIR
        / "baseline_random_forest_without_age.joblib"
    )

    joblib.dump(
        model_without_age,
        sensor_only_model_path,
    )

    print(
        f"Saved sensor-only model:\n"
        f"{sensor_only_model_path}"
    )

    return results_df


# ============================================================
# EXPERIMENT 2
# THRESHOLD ANALYSIS
# ============================================================

def run_threshold_analysis(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """
    Analyze classification thresholds.

    IMPORTANT:
        Threshold selection happens ONLY on validation data.

    The test set is evaluated only after the threshold has
    been selected.
    """

    print_section(
        "EXPERIMENT 2 - THRESHOLD ANALYSIS"
    )

    print(
        "Loading the original baseline Random Forest..."
    )

    if not BASELINE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Baseline model not found:\n"
            f"{BASELINE_MODEL_PATH}"
        )

    model = joblib.load(
        BASELINE_MODEL_PATH
    )

    # --------------------------------------------------------
    # Prepare data
    # --------------------------------------------------------

    X_train, y_train = prepare_features(
        train_df,
        remove_age=False,
    )

    X_validation, y_validation = (
        prepare_features(
            validation_df,
            remove_age=False,
        )
    )

    X_test, y_test = prepare_features(
        test_df,
        remove_age=False,
    )

    # --------------------------------------------------------
    # Validation probabilities
    # --------------------------------------------------------

    validation_probabilities = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )

    print()
    print(
        "Evaluating thresholds on "
        "VALIDATION data..."
    )

    threshold_results = []

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            y_validation,
            validation_probabilities,
            threshold,
        )

        threshold_results.append(
            metrics
        )

    threshold_df = pd.DataFrame(
        threshold_results
    )

    print()
    print(
        "Validation threshold results:"
    )

    print(
        threshold_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Select threshold
    #
    # We use F1 as the primary selection metric.
    # --------------------------------------------------------

    best_row = (
        threshold_df
        .sort_values(
            "f1_score",
            ascending=False,
        )
        .iloc[0]
    )

    best_threshold = float(
        best_row["threshold"]
    )

    print()
    print(
        f"Selected validation threshold: "
        f"{best_threshold:.2f}"
    )

    # --------------------------------------------------------
    # Save threshold analysis
    # --------------------------------------------------------

    threshold_output = (
        RESULTS_DIR
        / "threshold_analysis.csv"
    )

    threshold_df.to_csv(
        threshold_output,
        index=False,
    )

    print()
    print(
        f"Saved threshold analysis:\n"
        f"{threshold_output}"
    )

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    #
    # This is the first time we use the test set for
    # threshold evaluation.
    # --------------------------------------------------------

    print_section(
        "FINAL TEST EVALUATION "
        f"AT THRESHOLD {best_threshold:.2f}"
    )

    test_probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    test_accuracy = accuracy_score(
        y_test,
        test_predictions,
    )

    test_precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0,
    )

    test_recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0,
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0,
    )

    test_roc_auc = roc_auc_score(
        y_test,
        test_probabilities,
    )

    print(
        f"Accuracy : {test_accuracy:.4f}"
    )

    print(
        f"Precision: {test_precision:.4f}"
    )

    print(
        f"Recall   : {test_recall:.4f}"
    )

    print(
        f"F1-score : {test_f1:.4f}"
    )

    print(
        f"ROC-AUC  : {test_roc_auc:.4f}"
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_test,
        test_predictions,
    )

    print()
    print(
        "Test confusion matrix:"
    )

    print(matrix)

    # --------------------------------------------------------
    # Save test metrics
    # --------------------------------------------------------

    final_metrics = pd.DataFrame(
        [
            {
                "threshold": best_threshold,
                "accuracy": test_accuracy,
                "precision": test_precision,
                "recall": test_recall,
                "f1_score": test_f1,
                "roc_auc": test_roc_auc,
            }
        ]
    )

    final_metrics_path = (
        RESULTS_DIR
        / "final_threshold_test_metrics.csv"
    )

    final_metrics.to_csv(
        final_metrics_path,
        index=False,
    )

    print()
    print(
        f"Saved final threshold metrics:\n"
        f"{final_metrics_path}"
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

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

    confusion_path = (
        RESULTS_DIR
        / "final_threshold_confusion_matrix.csv"
    )

    confusion_df.to_csv(
        confusion_path
    )

    print(
        f"Saved final confusion matrix:\n"
        f"{confusion_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - Baseline Analysis"
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print_section(
        "LOADING DATASETS"
    )

    train_df = load_dataset(
        "train.csv"
    )

    validation_df = load_dataset(
        "validation.csv"
    )

    test_df = load_dataset(
        "test.csv"
    )

    # --------------------------------------------------------
    # Experiment 1
    # --------------------------------------------------------

    run_age_ablation(
        train_df,
        validation_df,
        test_df,
    )

    # --------------------------------------------------------
    # Experiment 2
    # --------------------------------------------------------

    run_threshold_analysis(
        train_df,
        validation_df,
        test_df,
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print_section(
        "PHASE 4.4 BASELINE ANALYSIS COMPLETE"
    )

    print(
        "Completed:"
    )

    print(
        "  1. Age ablation experiment"
    )

    print(
        "  2. Validation threshold analysis"
    )

    print(
        "  3. Final test evaluation"
    )

    print()
    print(
        "Next phase:"
    )

    print(
        "Deep-learning preparation "
        "(raw sensor sequences)."
    )


if __name__ == "__main__":
    main()