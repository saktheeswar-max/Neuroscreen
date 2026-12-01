
"""
NeuroScreen - PADS XGBoost Probability Analysis

Dataset:
    PADS frequency-domain features (96 features).

Model:
    XGBoost with the original classical ML configuration.

Evaluation:
    - Five patient-level folds.
    - Window-level class probabilities.
    - Participant-level mean probability aggregation.
    - Participant-level majority voting comparison.
    - Per-fold classification reports.
    - Pooled five-fold test evaluation.

Training:
    Training participants only.
    Balanced sample weights.
    Validation and test data are not used for fitting.

This is a research experiment, not clinical diagnostic validation.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "ml_features"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "xgboost_probability_analysis"
)

FEATURE_FILE = "frequency_domain_features.csv"
FOLD_FILE = "patient_fold_assignments.csv"

METADATA_COLUMNS = [
    "sample_index",
    "patient_id",
    "true_class",
    "label",
    "task",
    "wrist",
]

CLASS_NAMES = {
    0: "Healthy",
    1: "Parkinson's",
    2: "Essential Tremor",
    3: "Atypical Parkinsonism",
    4: "Multiple Sclerosis",
    5: "Other Movement Disorders",
}

CLASS_LABELS = list(CLASS_NAMES.keys())

# Explicit names avoid the Python f-string syntax issue.
PROBABILITY_COLUMNS = [
    "probability_0_Healthy",
    "probability_1_Parkinsons",
    "probability_2_Essential_Tremor",
    "probability_3_Atypical_Parkinsonism",
    "probability_4_Multiple_Sclerosis",
    "probability_5_Other_Movement_Disorders",
]

RANDOM_STATE = 42
N_FOLDS = 5
CPU_WORKERS = 4

# Same configuration as train_pads_classical_ml.py.

XGB_CONFIG = {
    "n_estimators": 250,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_lambda": 2.0,
    "objective": "multi:softprob",
    "num_class": 6,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "n_jobs": CPU_WORKERS,
    "random_state": RANDOM_STATE,
    "verbosity": 0,
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def print_section(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def validate_file(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )


def get_class_names():

    return [
        CLASS_NAMES[label]
        for label in CLASS_LABELS
    ]


# ============================================================
# 3. LOAD PATIENT-LEVEL FOLD ASSIGNMENTS
# ============================================================

def load_fold_assignments():

    print_section(
        "LOADING PATIENT-LEVEL FOLD ASSIGNMENTS"
    )

    path = DATA_DIR / FOLD_FILE

    validate_file(path)

    folds = pd.read_csv(path)

    required_columns = [
        "fold",
        "patient_id",
        "condition",
        "label",
        "split",
    ]

    missing = (
        set(required_columns)
        - set(folds.columns)
    )

    if missing:

        raise ValueError(
            f"Missing fold columns: {sorted(missing)}"
        )

    folds["patient_id"] = (
        folds["patient_id"].astype(str)
    )

    folds["fold"] = pd.to_numeric(
        folds["fold"],
        errors="raise",
    ).astype(int)

    if folds.duplicated(
        ["fold", "patient_id"]
    ).any():

        raise ValueError(
            "Duplicate participant assignments found."
        )

    expected_splits = {
        "train",
        "validation",
        "test",
    }

    if set(folds["split"].unique()) != expected_splits:

        raise ValueError(
            "Unexpected split names in fold assignments."
        )

    if sorted(folds["fold"].unique()) != list(
        range(1, N_FOLDS + 1)
    ):

        raise ValueError(
            "Expected folds 1 through 5."
        )

    print(
        "Total participants:",
        folds["patient_id"].nunique(),
    )

    for fold_number in range(1, N_FOLDS + 1):

        current = folds[
            folds["fold"] == fold_number
        ]

        counts = (
            current["split"]
            .value_counts()
            .to_dict()
        )

        print(
            f"Fold {fold_number}: {counts}"
        )

    return folds


# ============================================================
# 4. LOAD FREQUENCY FEATURE DATASET
# ============================================================

def load_feature_dataset():

    print_section(
        "LOADING PADS FREQUENCY-DOMAIN FEATURES"
    )

    path = DATA_DIR / FEATURE_FILE

    validate_file(path)

    df = pd.read_csv(path)

    missing = (
        set(METADATA_COLUMNS)
        - set(df.columns)
    )

    if missing:

        raise ValueError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    if df["sample_index"].duplicated().any():

        raise ValueError(
            "Duplicate sample indices found."
        )

    df["patient_id"] = (
        df["patient_id"].astype(str)
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    feature_columns = [
        column
        for column in df.columns
        if column not in METADATA_COLUMNS
    ]

    if len(feature_columns) != 96:

        raise ValueError(
            f"Expected 96 frequency features, "
            f"but found {len(feature_columns)}."
        )

    X = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    y = df["label"].to_numpy(
        dtype=np.int64
    )

    if not np.isfinite(X).all():

        raise ValueError(
            "Feature dataset contains NaN or infinite values."
        )

    if not set(np.unique(y)).issubset(
        set(CLASS_LABELS)
    ):

        raise ValueError(
            "Unexpected class labels found."
        )

    print("Total windows:", len(df))
    print("Number of features:", len(feature_columns))

    print(
        "Number of participants:",
        df["patient_id"].nunique(),
    )

    print("\nParticipant distribution by class:")

    print(
        df.groupby("label")["patient_id"]
        .nunique()
        .rename("participants")
    )

    print("\nFeature dataset loaded successfully.")

    return df, X, y, feature_columns


# ============================================================
# 5. VERIFY DATASET ALIGNMENT
# ============================================================

def verify_alignment(df, folds):

    dataset_patients = set(
        df["patient_id"].unique()
    )

    fold_patients = set(
        folds["patient_id"].unique()
    )

    if dataset_patients != fold_patients:

        raise ValueError(
            "Feature dataset participants do not match "
            "the fold assignments."
        )

    patient_labels = (
        df.groupby("patient_id")["label"]
        .nunique()
    )

    if not (patient_labels == 1).all():

        raise ValueError(
            "A participant has inconsistent class labels."
        )

    print(
        "Dataset and fold participant alignment verified."
    )


# ============================================================
# 6. GET TRAIN / VALIDATION / TEST INDICES
# ============================================================

def get_split_indices(
    df,
    fold_assignments,
    fold_number,
):

    current = fold_assignments[
        fold_assignments["fold"] == fold_number
    ]

    patient_sets = {}

    for split in [
        "train",
        "validation",
        "test",
    ]:

        patient_sets[split] = set(
            current.loc[
                current["split"] == split,
                "patient_id",
            ]
        )

    train_patients = patient_sets["train"]
    validation_patients = patient_sets["validation"]
    test_patients = patient_sets["test"]

    # Check patient-level leakage.

    if train_patients & validation_patients:

        raise RuntimeError(
            "Train/validation participant leakage detected."
        )

    if train_patients & test_patients:

        raise RuntimeError(
            "Train/test participant leakage detected."
        )

    if validation_patients & test_patients:

        raise RuntimeError(
            "Validation/test participant leakage detected."
        )

    all_patients = (
        train_patients
        | validation_patients
        | test_patients
    )

    if all_patients != set(
        df["patient_id"].unique()
    ):

        raise RuntimeError(
            "Some participants are missing from this fold."
        )

    patient_ids = (
        df["patient_id"].to_numpy()
    )

    indices = {}

    for split, patients in patient_sets.items():

        indices[split] = np.flatnonzero(
            np.isin(
                patient_ids,
                list(patients),
            )
        )

    print(
        f"\nFold {fold_number} window counts:"
    )

    for split in [
        "train",
        "validation",
        "test",
    ]:

        print(
            f"{split}: {len(indices[split]):,} windows, "
            f"{len(patient_sets[split])} participants"
        )

    return indices


# ============================================================
# 7. TRAIN XGBOOST
# ============================================================

def train_xgboost(X_train, y_train):

    print_section(
        "TRAINING XGBOOST"
    )

    model = XGBClassifier(
        **XGB_CONFIG
    )

    # Same balanced sample-weight strategy as the
    # original classical ML experiment.

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    print(
        "Training windows:",
        len(X_train),
    )

    print(
        "Training class distribution:"
    )

    print(
        pd.Series(y_train)
        .value_counts()
        .sort_index()
    )

    print(
        "\nApplying balanced sample weights."
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        verbose=False,
    )

    print(
        "\nXGBoost training completed."
    )

    return model


# ============================================================
# 8. PREDICT CLASS PROBABILITIES
# ============================================================

def predict_probabilities(model, X):

    probabilities = model.predict_proba(X)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if probabilities.ndim != 2:

        raise RuntimeError(
            "Unexpected probability array dimensions."
        )

    if probabilities.shape[1] != len(CLASS_LABELS):

        raise RuntimeError(
            "Expected six class probabilities, "
            f"received {probabilities.shape[1]}."
        )

    if not np.isfinite(probabilities).all():

        raise RuntimeError(
            "Invalid probability values detected."
        )

    if (probabilities < 0).any():

        raise RuntimeError(
            "Negative probability values detected."
        )

    row_sums = probabilities.sum(axis=1)

    if (row_sums <= 0).any():

        raise RuntimeError(
            "Probability row with zero total probability found."
        )

    # Normalize small floating-point differences.

    probabilities = (
        probabilities
        / row_sums[:, np.newaxis]
    )

    return probabilities


# ============================================================
# 9. CREATE WINDOW-LEVEL PROBABILITY DATAFRAME
# ============================================================

def create_window_probability_dataframe(
    df,
    indices,
    probabilities,
    fold_number,
    split_name,
):

    subset = (
        df.iloc[indices]
        .reset_index(drop=True)
    )

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    result = pd.DataFrame({

        "fold": fold_number,

        "split": split_name,

        "sample_index": subset["sample_index"],

        "patient_id": subset["patient_id"],

        "true_label": subset["label"],

        "predicted_label": predictions,

        "task": subset["task"],

        "wrist": subset["wrist"],

    })

    for class_index, column_name in enumerate(
        PROBABILITY_COLUMNS
    ):

        result[column_name] = (
            probabilities[:, class_index]
        )

    return result


# ============================================================
# 10. PARTICIPANT-LEVEL PROBABILITY AGGREGATION
# ============================================================

def aggregate_participant_probabilities(window_df):

    participant_rows = []

    for patient_id, group in window_df.groupby(
        "patient_id",
        sort=True,
    ):

        true_labels = (
            group["true_label"].unique()
        )

        if len(true_labels) != 1:

            raise RuntimeError(
                f"Inconsistent true labels for {patient_id}."
            )

        true_label = int(
            true_labels[0]
        )

        # Method 1:
        # Average six class probabilities across
        # all windows for this participant.

        mean_probabilities = (
            group[PROBABILITY_COLUMNS]
            .mean()
            .to_numpy(dtype=np.float64)
        )

        mean_probabilities = (
            mean_probabilities
            / mean_probabilities.sum()
        )

        mean_probability_prediction = int(
            np.argmax(mean_probabilities)
        )

        # Method 2:
        # Original majority-vote approach.

        majority_vote_prediction = int(
            group["predicted_label"]
            .value_counts()
            .idxmax()
        )

        row = {

            "patient_id": patient_id,

            "true_label": true_label,

            "mean_probability_prediction": (
                mean_probability_prediction
            ),

            "majority_vote_prediction": (
                majority_vote_prediction
            ),

            "number_of_windows": len(group),

        }

        for index, column_name in enumerate(
            PROBABILITY_COLUMNS
        ):

            row[column_name] = (
                mean_probabilities[index]
            )

        participant_rows.append(row)

    return pd.DataFrame(
        participant_rows
    )


# ============================================================
# 11. CALCULATE CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    probabilities=None,
):

    result = {

        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        ),

        "balanced_accuracy": (
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

    }

    if probabilities is not None:

        result["multiclass_log_loss"] = log_loss(
            y_true,
            probabilities,
            labels=CLASS_LABELS,
        )

    return result


# ============================================================
# 12. SAVE CLASSIFICATION REPORTS
# ============================================================

def save_classification_outputs(
    y_true,
    y_pred,
    output_dir,
    prefix,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    class_names = get_class_names()

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
    )

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    )

    cm_df.to_csv(
        output_dir
        / f"{prefix}_confusion_matrix.csv"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        report
    ).transpose().to_csv(
        output_dir
        / f"{prefix}_classification_report.csv"
    )


# ============================================================
# 13. EVALUATE ONE SPLIT
# ============================================================

def evaluate_split(
    window_df,
    fold_number,
    split_name,
):

    participant_df = (
        aggregate_participant_probabilities(
            window_df
        )
    )

    y_true = (
        participant_df["true_label"]
        .to_numpy(dtype=np.int64)
    )

    mean_predictions = (
        participant_df[
            "mean_probability_prediction"
        ].to_numpy(dtype=np.int64)
    )

    vote_predictions = (
        participant_df[
            "majority_vote_prediction"
        ].to_numpy(dtype=np.int64)
    )

    mean_probabilities = (
        participant_df[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=np.float64)
    )

    # Participant mean probability metrics.

    mean_metrics = calculate_metrics(
        y_true,
        mean_predictions,
        mean_probabilities,
    )

    # Participant majority vote metrics.

    vote_metrics = calculate_metrics(
        y_true,
        vote_predictions,
    )

    # Window-level metrics.

    window_true = (
        window_df["true_label"]
        .to_numpy(dtype=np.int64)
    )

    window_pred = (
        window_df["predicted_label"]
        .to_numpy(dtype=np.int64)
    )

    window_probabilities = (
        window_df[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=np.float64)
    )

    window_metrics = calculate_metrics(
        window_true,
        window_pred,
        window_probabilities,
    )

    output_dir = (
        OUTPUT_DIR
        / f"fold_{fold_number}"
        / split_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save participant probabilities.

    participant_df.to_csv(
        output_dir
        / "participant_mean_probabilities.csv",
        index=False,
    )

    # Save participant-level reports.

    save_classification_outputs(
        y_true,
        mean_predictions,
        output_dir,
        "mean_probability",
    )

    save_classification_outputs(
        y_true,
        vote_predictions,
        output_dir,
        "majority_vote",
    )

    # Save window-level reports.

    save_classification_outputs(
        window_true,
        window_pred,
        output_dir,
        "window_level",
    )

    result_rows = []

    methods = [
        (
            "window_probability",
            window_metrics,
        ),
        (
            "participant_mean_probability",
            mean_metrics,
        ),
        (
            "participant_majority_vote",
            vote_metrics,
        ),
    ]

    for method, metrics in methods:

        row = {

            "fold": fold_number,

            "split": split_name,

            "method": method,

            "windows": len(window_df),

            "participants": len(participant_df),

        }

        row.update(metrics)

        result_rows.append(row)

    print_section(
        f"FOLD {fold_number} - {split_name.upper()} RESULTS"
    )

    for method, metrics in [
        (
            "PARTICIPANT MEAN PROBABILITY",
            mean_metrics,
        ),
        (
            "PARTICIPANT MAJORITY VOTE",
            vote_metrics,
        ),
    ]:

        print(f"\n{method}")

        for metric_name, value in metrics.items():

            print(
                f"{metric_name}: {value:.4f}"
            )

    return (
        result_rows,
        participant_df,
    )


# ============================================================
# 14. RUN ONE FOLD
# ============================================================

def run_fold(
    df,
    X,
    y,
    folds,
    fold_number,
):

    print_section(
        f"RUNNING FOLD {fold_number}"
    )

    indices = get_split_indices(
        df,
        folds,
        fold_number,
    )

    train_indices = indices["train"]

    X_train = X[train_indices]
    y_train = y[train_indices]

    # Train only on training participants.

    model = train_xgboost(
        X_train,
        y_train,
    )

    all_results = []

    test_participant_predictions = None

    # Validation and test are evaluated separately.

    for split_name in [
        "validation",
        "test",
    ]:

        split_indices = indices[split_name]

        X_split = X[split_indices]

        probabilities = predict_probabilities(
            model,
            X_split,
        )

        window_df = (
            create_window_probability_dataframe(
                df,
                split_indices,
                probabilities,
                fold_number,
                split_name,
            )
        )

        output_dir = (
            OUTPUT_DIR
            / f"fold_{fold_number}"
            / split_name
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save window-level probabilities.

        window_df.to_csv(
            output_dir
            / "window_level_probabilities.csv",
            index=False,
        )

        (
            result_rows,
            participant_df,
        ) = evaluate_split(
            window_df,
            fold_number,
            split_name,
        )

        all_results.extend(
            result_rows
        )

        if split_name == "test":

            test_participant_predictions = (
                participant_df
            )

        del probabilities
        del window_df

    return (
        all_results,
        test_participant_predictions,
    )


# ============================================================
# 15. POOLED FIVE-FOLD TEST EVALUATION
# ============================================================

def evaluate_pooled_test_results(
    all_test_participants,
):

    print_section(
        "POOLED FIVE-FOLD TEST EVALUATION"
    )

    pooled = pd.concat(
        all_test_participants,
        ignore_index=True,
    )

    if pooled["patient_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate participants found in pooled test results."
        )

    print(
        "Unique test participants:",
        pooled["patient_id"].nunique(),
    )

    if len(pooled) != 469:

        print(
            "WARNING: Expected 469 test participants. "
            f"Found {len(pooled)}."
        )

    y_true = (
        pooled["true_label"]
        .to_numpy(dtype=np.int64)
    )

    mean_predictions = (
        pooled[
            "mean_probability_prediction"
        ].to_numpy(dtype=np.int64)
    )

    vote_predictions = (
        pooled[
            "majority_vote_prediction"
        ].to_numpy(dtype=np.int64)
    )

    mean_probabilities = (
        pooled[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=np.float64)
    )

    mean_metrics = calculate_metrics(
        y_true,
        mean_predictions,
        mean_probabilities,
    )

    vote_metrics = calculate_metrics(
        y_true,
        vote_predictions,
    )

    pooled_dir = (
        OUTPUT_DIR
        / "pooled_test_results"
    )

    pooled_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pooled.to_csv(
        pooled_dir
        / "pooled_test_participant_probabilities.csv",
        index=False,
    )

    save_classification_outputs(
        y_true,
        mean_predictions,
        pooled_dir,
        "mean_probability",
    )

    save_classification_outputs(
        y_true,
        vote_predictions,
        pooled_dir,
        "majority_vote",
    )

    metrics = {

        "number_of_participants": len(pooled),

        "mean_probability": mean_metrics,

        "majority_vote": vote_metrics,

    }

    save_json(
        metrics,
        pooled_dir
        / "pooled_test_metrics.json",
    )

    print("\nPOOLED PARTICIPANT MEAN PROBABILITY")

    for name, value in mean_metrics.items():

        print(
            f"{name}: {value:.4f}"
        )

    print("\nPOOLED PARTICIPANT MAJORITY VOTE")

    for name, value in vote_metrics.items():

        print(
            f"{name}: {value:.4f}"
        )

    return metrics


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print_section(
        "NEUROSCREEN - XGBOOST PROBABILITY ANALYSIS"
    )

    print("Dataset: PADS")

    print("Features: 96 frequency-domain features")

    print("Folds:", N_FOLDS)

    print("Classes:", len(CLASS_LABELS))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    folds = load_fold_assignments()

    df, X, y, feature_columns = (
        load_feature_dataset()
    )

    verify_alignment(
        df,
        folds,
    )

    all_fold_results = []

    all_test_participant_predictions = []

    # --------------------------------------------------------
    # Run all five patient-level folds.
    # --------------------------------------------------------

    for fold_number in range(
        1,
        N_FOLDS + 1,
    ):

        (
            fold_results,
            test_participant_predictions,
        ) = run_fold(
            df,
            X,
            y,
            folds,
            fold_number,
        )

        all_fold_results.extend(
            fold_results
        )

        all_test_participant_predictions.append(
            test_participant_predictions
        )

    # --------------------------------------------------------
    # Save fold-level results.
    # --------------------------------------------------------

    print_section(
        "SAVING FOLD-LEVEL RESULTS"
    )

    results_df = pd.DataFrame(
        all_fold_results
    )

    results_path = (
        OUTPUT_DIR
        / "all_fold_probability_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    # --------------------------------------------------------
    # Five-fold mean test summary.
    # --------------------------------------------------------

    test_results = results_df[
        results_df["split"] == "test"
    ].copy()

    summary = (
        test_results
        .groupby("method")
        .agg(
            folds=("fold", "nunique"),

            mean_accuracy=("accuracy", "mean"),

            std_accuracy=("accuracy", "std"),

            mean_macro_f1=("macro_f1", "mean"),

            std_macro_f1=("macro_f1", "std"),

            mean_balanced_accuracy=(
                "balanced_accuracy",
                "mean",
            ),

            std_balanced_accuracy=(
                "balanced_accuracy",
                "std",
            ),

            mean_log_loss=(
                "multiclass_log_loss",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR
        / "five_fold_test_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print_section(
        "FIVE-FOLD MEAN TEST SUMMARY"
    )

    print(
        summary.to_string(index=False)
    )

    # --------------------------------------------------------
    # Pooled participant-level test evaluation.
    # --------------------------------------------------------

    pooled_metrics = (
        evaluate_pooled_test_results(
            all_test_participant_predictions
        )
    )

    # --------------------------------------------------------
    # Save experiment configuration.
    # --------------------------------------------------------

    configuration = {

        "project": "NeuroScreen",

        "dataset": "PADS",

        "feature_dataset": FEATURE_FILE,

        "number_of_features": len(feature_columns),

        "number_of_classes": len(CLASS_LABELS),

        "class_names": CLASS_NAMES,

        "number_of_folds": N_FOLDS,

        "model": "XGBoost",

        "xgboost_configuration": XGB_CONFIG,

        "class_weighting": (
            "compute_sample_weight(class_weight='balanced') "
            "using training windows only."
        ),

        "training_strategy": (
            "Training participants only. "
            "Validation and test participants are excluded from fitting."
        ),

        "participant_probability_aggregation": (
            "Arithmetic mean of window-level class probabilities "
            "for each participant, followed by argmax."
        ),

        "comparison_method": (
            "Original participant-level majority vote."
        ),

        "probability_calibration": (
            "No probability calibration was applied. "
            "XGBoost probabilities should not automatically be "
            "interpreted as calibrated clinical confidence."
        ),

        "test_data_used_for_training": False,

        "test_data_used_for_tuning": False,

        "pooled_test_metrics": pooled_metrics,

        "research_note": (
            "Research evaluation using PADS. "
            "Not clinical diagnostic validation."
        ),

    }

    save_json(
        configuration,
        OUTPUT_DIR
        / "experiment_configuration.json",
    )

    # --------------------------------------------------------
    # Completion.
    # --------------------------------------------------------

    print_section(
        "XGBOOST PROBABILITY ANALYSIS COMPLETED"
    )

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    print("\nFold results:")

    print(results_path)

    print("\nFive-fold summary:")

    print(summary_path)

    print("\nPooled participant results:")

    print(
        OUTPUT_DIR
        / "pooled_test_results"
    )

    print(
        "\nMean probability and majority vote "
        "are different aggregation methods."
    )

    print(
        "\nThe five-fold mean and pooled metrics "
        "are different evaluation summaries."
    )

    print(
        "\nThese results are research findings, "
        "not clinical diagnostic validation."
    )


if __name__ == "__main__":

    main()
