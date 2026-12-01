"""
NeuroScreen - Baseline Machine Learning Training

Phase 4.1

Models:
    1. Logistic Regression
    2. Random Forest

Task:
    Healthy       -> 0
    Parkinson's   -> 1

Important:
    - Training data is used for model fitting.
    - Validation data is used for model comparison.
    - Test data is used only for final evaluation.
    - Patient-level splitting was already performed during
      Phase 3 preprocessing.

Input:
    ai/datasets/processed/pads/
        train.csv
        validation.csv
        test.csv

Output:
    ai/models/
        baseline_logistic_regression.joblib
        baseline_random_forest.joblib

    ai/evaluation/results/
        baseline_metrics.csv
        baseline_test_predictions.csv
        confusion_matrix.csv
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TARGET_COLUMN = "label"

# These columns describe the recording/patient but are not
# directly used as numerical ML features.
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
# HELPERS
# ============================================================

def print_section(title: str) -> None:
    """Print a formatted section heading."""

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def load_dataset(filename: str) -> pd.DataFrame:
    """Load one processed CSV file."""

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found:\n{path}"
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


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate numerical features from metadata and target.

    Only numerical feature columns are retained.
    """

    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' "
            f"not found."
        )

    y = dataframe[TARGET_COLUMN].astype(int)

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in NON_FEATURE_COLUMNS
    ]

    X = dataframe[feature_columns].copy()

    # Keep only numeric columns.
    X = X.select_dtypes(
        include=[np.number]
    )

    if X.empty:
        raise ValueError(
            "No numerical feature columns were found."
        )

    # Replace invalid values.
    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X = X.fillna(0.0)

    print()
    print(
        f"Numerical features used: {X.shape[1]}"
    )

    print()
    print("Feature columns:")

    for column in X.columns:
        print(f"  {column}")

    return X, y


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    X,
    y,
    model_name: str,
) -> dict[str, float]:
    """Evaluate a trained classifier."""

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    accuracy = accuracy_score(
        y,
        predictions,
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y,
        probabilities,
    )

    print()
    print(
        f"----- {model_name} -----"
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
    print("Classification report:")

    print(
        classification_report(
            y,
            predictions,
            target_names=[
                "Healthy",
                "Parkinson's",
            ],
            zero_division=0,
        )
    )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
    }


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - Baseline ML Training"
    )

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print_section(
        "LOADING PROCESSED DATASETS"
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
    # Prepare features
    # --------------------------------------------------------

    print_section(
        "PREPARING FEATURES"
    )

    X_train, y_train = prepare_features(
        train_df
    )

    X_validation, y_validation = (
        prepare_features(
            validation_df
        )
    )

    X_test, y_test = prepare_features(
        test_df
    )

    # --------------------------------------------------------
    # Make sure feature columns match
    # --------------------------------------------------------

    if list(X_train.columns) != list(
        X_validation.columns
    ):
        raise ValueError(
            "Training and validation feature columns do not match."
        )

    if list(X_train.columns) != list(
        X_test.columns
    ):
        raise ValueError(
            "Training and test feature columns do not match."
        )

    # --------------------------------------------------------
    # Model 1: Logistic Regression
    # --------------------------------------------------------

    print_section(
        "TRAINING LOGISTIC REGRESSION"
    )

    logistic_model = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    logistic_model.fit(
        X_train,
        y_train,
    )

    print(
        "Logistic Regression training complete."
    )

    # --------------------------------------------------------
    # Validation evaluation
    # --------------------------------------------------------

    logistic_validation_metrics = (
        evaluate_model(
            logistic_model,
            X_validation,
            y_validation,
            "Logistic Regression - Validation",
        )
    )

    # --------------------------------------------------------
    # Model 2: Random Forest
    # --------------------------------------------------------

    print_section(
        "TRAINING RANDOM FOREST"
    )

    random_forest_model = (
        RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    random_forest_model.fit(
        X_train,
        y_train,
    )

    print(
        "Random Forest training complete."
    )

    # --------------------------------------------------------
    # Validation evaluation
    # --------------------------------------------------------

    random_forest_validation_metrics = (
        evaluate_model(
            random_forest_model,
            X_validation,
            y_validation,
            "Random Forest - Validation",
        )
    )

    # --------------------------------------------------------
    # Compare validation models
    # --------------------------------------------------------

    print_section(
        "VALIDATION MODEL COMPARISON"
    )

    validation_metrics = pd.DataFrame(
        [
            logistic_validation_metrics,
            random_forest_validation_metrics,
        ]
    )

    print(
        validation_metrics.to_string(
            index=False
        )
    )

    # Select best model using F1 score.
    best_model_name = (
        validation_metrics.sort_values(
            "f1_score",
            ascending=False,
        )
        .iloc[0]["model"]
    )

    if best_model_name.startswith(
        "Logistic Regression"
    ):
        best_model = logistic_model
        best_short_name = (
            "Logistic Regression"
        )
        best_filename = (
            "baseline_logistic_regression.joblib"
        )

    else:
        best_model = random_forest_model
        best_short_name = "Random Forest"
        best_filename = (
            "baseline_random_forest.joblib"
        )

    print()
    print(
        f"Selected baseline model: "
        f"{best_short_name}"
    )

    # --------------------------------------------------------
    # Final test evaluation
    #
    # IMPORTANT:
    # The test set is used only after model selection.
    # --------------------------------------------------------

    print_section(
        "FINAL TEST EVALUATION"
    )

    test_metrics = evaluate_model(
        best_model,
        X_test,
        y_test,
        f"{best_short_name} - Test",
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    test_predictions = best_model.predict(
        X_test
    )

    matrix = confusion_matrix(
        y_test,
        test_predictions,
    )

    print()
    print("Confusion Matrix:")
    print(matrix)

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / best_filename
    )

    joblib.dump(
        best_model,
        model_path,
    )

    print()
    print(
        f"Saved best model:\n{model_path}"
    )

    # --------------------------------------------------------
    # Save validation metrics
    # --------------------------------------------------------

    validation_path = (
        RESULTS_DIR
        / "baseline_validation_metrics.csv"
    )

    validation_metrics.to_csv(
        validation_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save test metrics
    # --------------------------------------------------------

    test_metrics_df = pd.DataFrame(
        [test_metrics]
    )

    test_metrics_path = (
        RESULTS_DIR
        / "baseline_test_metrics.csv"
    )

    test_metrics_df.to_csv(
        test_metrics_path,
        index=False,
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
        / "baseline_confusion_matrix.csv"
    )

    confusion_df.to_csv(
        confusion_path
    )

    # --------------------------------------------------------
    # Save test predictions
    # --------------------------------------------------------

    predictions_df = test_df[
        [
            "patient_id",
            "condition",
            "label",
            "task",
            "wrist",
        ]
    ].copy()

    predictions_df[
        "predicted_label"
    ] = test_predictions

    predictions_df[
        "predicted_condition"
    ] = np.where(
        test_predictions == 1,
        "Parkinson's",
        "Healthy",
    )

    predictions_df[
        "prediction_probability"
    ] = best_model.predict_proba(
        X_test
    )[:, 1]

    predictions_path = (
        RESULTS_DIR
        / "baseline_test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_section(
        "BASELINE ML TRAINING COMPLETE"
    )

    print(
        f"Best model: {best_short_name}"
    )

    print(
        f"Test Accuracy : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Test Precision: "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"Test Recall   : "
        f"{test_metrics['recall']:.4f}"
    )

    print(
        f"Test F1-score : "
        f"{test_metrics['f1_score']:.4f}"
    )

    print(
        f"Test ROC-AUC  : "
        f"{test_metrics['roc_auc']:.4f}"
    )

    print()
    print("Saved results:")

    print(
        f"  Model      : {model_path}"
    )

    print(
        f"  Validation : {validation_path}"
    )

    print(
        f"  Test       : {test_metrics_path}"
    )

    print(
        f"  Confusion  : {confusion_path}"
    )

    print(
        f"  Predictions: {predictions_path}"
    )


if __name__ == "__main__":
    main()
