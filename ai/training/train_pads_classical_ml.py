
"""
NeuroScreen - PADS Classical Machine Learning Experiments

Experiments:
    1. Time-domain + Random Forest
    2. Frequency-domain + Random Forest
    3. Combined + Random Forest
    4. Time-domain + Linear SVM
    5. Frequency-domain + Linear SVM
    6. Combined + Linear SVM
    7. Time-domain + XGBoost
    8. Frequency-domain + XGBoost
    9. Combined + XGBoost

Evaluation:
    - Existing five patient-level folds
    - Training, validation and test metrics
    - Window-level metrics
    - Participant-level majority-vote metrics

All preprocessing is fitted on training data only.
No test data is used for training or tuning.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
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
    / "classical_ml"
)

DATASETS = {
    "time_domain": "time_domain_features.csv",
    "frequency_domain": "frequency_domain_features.csv",
    "combined": "combined_features.csv",
}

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

RANDOM_STATE = 42
N_FOLDS = 5

# CPU settings
CPU_WORKERS = 4

# Random Forest settings
RF_CONFIG = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "n_jobs": CPU_WORKERS,
    "random_state": RANDOM_STATE,
}

# Linear SVM settings
SVM_CONFIG = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 5000,
    "tol": 1e-3,
    "dual": "auto",
    "random_state": RANDOM_STATE,
}

# XGBoost settings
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
# 2. UTILITIES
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


# ============================================================
# 3. LOAD FOLD ASSIGNMENTS
# ============================================================

def load_fold_assignments():

    print_section("LOADING PATIENT-LEVEL FOLD ASSIGNMENTS")

    path = DATA_DIR / FOLD_FILE

    validate_file(path)

    folds = pd.read_csv(path)

    required = [
        "fold",
        "patient_id",
        "condition",
        "label",
        "split",
    ]

    missing = set(required) - set(folds.columns)

    if missing:
        raise ValueError(
            f"Missing fold columns: {sorted(missing)}"
        )

    folds["patient_id"] = folds["patient_id"].astype(str)

    if folds.duplicated(["fold", "patient_id"]).any():
        raise ValueError(
            "Duplicate participant assignments found."
        )

    expected_splits = {
        "train",
        "validation",
        "test",
    }

    if set(folds["split"].unique()) != expected_splits:
        raise ValueError("Unexpected split names.")

    if sorted(folds["fold"].unique()) != list(
        range(1, N_FOLDS + 1)
    ):
        raise ValueError("Expected folds 1 through 5.")

    print("Participants:", folds["patient_id"].nunique())

    for fold_number in range(1, N_FOLDS + 1):

        current = folds[
            folds["fold"] == fold_number
        ]

        counts = current["split"].value_counts().to_dict()

        print(f"Fold {fold_number}: {counts}")

    return folds


# ============================================================
# 4. LOAD ONE FEATURE DATASET
# ============================================================

def load_feature_dataset(dataset_name, filename):

    print_section(
        f"LOADING FEATURE DATASET: {dataset_name}"
    )

    path = DATA_DIR / filename

    validate_file(path)

    df = pd.read_csv(path)

    missing = set(METADATA_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    if df["sample_index"].duplicated().any():
        raise ValueError(
            f"Duplicate sample indices in {filename}"
        )

    df["patient_id"] = df["patient_id"].astype(str)

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    feature_columns = [
        column
        for column in df.columns
        if column not in METADATA_COLUMNS
    ]

    if len(feature_columns) == 0:
        raise ValueError("No feature columns found.")

    X = df[feature_columns].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)

    if not np.isfinite(X).all():
        raise ValueError(
            f"Missing or infinite values in {filename}"
        )

    if not set(np.unique(y)).issubset(set(CLASS_LABELS)):
        raise ValueError(
            f"Unexpected class labels in {filename}"
        )

    print("Rows:", len(df))
    print("Features:", len(feature_columns))
    print("Participants:", df["patient_id"].nunique())

    print("\nClass distribution:")

    print(
        df.groupby("label")["patient_id"]
        .nunique()
        .rename("participants")
    )

    return df, X, y, feature_columns


# ============================================================
# 5. VERIFY DATASET AND FOLD ALIGNMENT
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
            "Feature dataset participants do not match fold participants."
        )

    patient_labels = (
        df.groupby("patient_id")["label"]
        .nunique()
    )

    if not (patient_labels == 1).all():
        raise ValueError(
            "A participant has inconsistent class labels."
        )

    print("Dataset/fold participant alignment verified.")


# ============================================================
# 6. GET PARTICIPANT-LEVEL SPLITS
# ============================================================

def get_split_indices(df, fold_assignments, fold_number):

    current = fold_assignments[
        fold_assignments["fold"] == fold_number
    ]

    patient_sets = {
        split: set(
            current.loc[
                current["split"] == split,
                "patient_id",
            ]
        )
        for split in [
            "train",
            "validation",
            "test",
        ]
    }

    train_patients = patient_sets["train"]
    validation_patients = patient_sets["validation"]
    test_patients = patient_sets["test"]

    # Check patient leakage.
    if train_patients & validation_patients:
        raise RuntimeError(
            f"Patient leakage: train/validation in fold {fold_number}"
        )

    if train_patients & test_patients:
        raise RuntimeError(
            f"Patient leakage: train/test in fold {fold_number}"
        )

    if validation_patients & test_patients:
        raise RuntimeError(
            f"Patient leakage: validation/test in fold {fold_number}"
        )

    all_patients = (
        train_patients
        | validation_patients
        | test_patients
    )

    if all_patients != set(df["patient_id"].unique()):
        raise RuntimeError(
            f"Some participants are missing in fold {fold_number}."
        )

    patient_ids = df["patient_id"].to_numpy()

    indices = {
        split: np.flatnonzero(
            np.isin(patient_ids, list(patients))
        )
        for split, patients in patient_sets.items()
    }

    print(
        f"\nFold {fold_number} window counts: "
        f"train={len(indices['train']):,}, "
        f"validation={len(indices['validation']):,}, "
        f"test={len(indices['test']):,}"
    )

    print(
        f"Participant counts: "
        f"train={len(train_patients)}, "
        f"validation={len(validation_patients)}, "
        f"test={len(test_patients)}"
    )

    return indices


# ============================================================
# 7. BUILD MODELS
# ============================================================

def build_model(model_name):

    if model_name == "random_forest":

        return RandomForestClassifier(
            **RF_CONFIG
        )

    if model_name == "linear_svm":

        return Pipeline([
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LinearSVC(**SVM_CONFIG),
            ),
        ])

    if model_name == "xgboost":

        return XGBClassifier(
            **XGB_CONFIG
        )

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# ============================================================
# 8. TRAIN MODELS
# ============================================================

def train_model(model, model_name, X_train, y_train):

    if model_name == "xgboost":

        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights,
            verbose=False,
        )

    else:

        model.fit(
            X_train,
            y_train,
        )

    return model


# ============================================================
# 9. PARTICIPANT-LEVEL MAJORITY VOTE
# ============================================================

def participant_level_predictions(
    patient_ids,
    y_true,
    y_pred,
):

    window_results = pd.DataFrame({
        "patient_id": patient_ids,
        "true_label": y_true,
        "predicted_label": y_pred,
    })

    # Every participant must have one true class.
    true_counts = (
        window_results.groupby("patient_id")["true_label"]
        .nunique()
    )

    if not (true_counts == 1).all():
        raise RuntimeError(
            "Inconsistent participant-level ground truth."
        )

    participant_rows = []

    for patient_id, group in window_results.groupby(
        "patient_id"
    ):

        true_label = int(group["true_label"].iloc[0])

        # Deterministic majority vote.
        vote_counts = (
            group["predicted_label"]
            .value_counts()
        )

        predicted_label = int(
            vote_counts.index[0]
        )

        participant_rows.append({
            "patient_id": patient_id,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "number_of_windows": len(group),
        })

    return pd.DataFrame(participant_rows)


# ============================================================
# 10. EVALUATION
# ============================================================

def evaluate_predictions(
    y_true,
    y_pred,
    patient_ids,
    model_name,
    dataset_name,
    fold_number,
    split_name,
):

    # Window-level metrics.
    window_accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    window_macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    window_balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    # Participant-level metrics.
    participant_df = participant_level_predictions(
        patient_ids,
        y_true,
        y_pred,
    )

    participant_true = participant_df[
        "true_label"
    ].to_numpy()

    participant_pred = participant_df[
        "predicted_label"
    ].to_numpy()

    participant_accuracy = accuracy_score(
        participant_true,
        participant_pred,
    )

    participant_macro_f1 = f1_score(
        participant_true,
        participant_pred,
        average="macro",
        zero_division=0,
    )

    participant_balanced_accuracy = (
        balanced_accuracy_score(
            participant_true,
            participant_pred,
        )
    )

    result = {
        "dataset": dataset_name,
        "model": model_name,
        "fold": fold_number,
        "split": split_name,

        "windows": len(y_true),
        "participants": len(participant_df),

        "window_accuracy": window_accuracy,
        "window_macro_f1": window_macro_f1,
        "window_balanced_accuracy": window_balanced_accuracy,

        "participant_accuracy": participant_accuracy,
        "participant_macro_f1": participant_macro_f1,
        "participant_balanced_accuracy": (
            participant_balanced_accuracy
        ),
    }

    print(
        f"\n{split_name.upper()} RESULTS"
    )

    print(
        f"Window accuracy: {window_accuracy:.4f}"
    )

    print(
        f"Window macro-F1: {window_macro_f1:.4f}"
    )

    print(
        f"Window balanced accuracy: "
        f"{window_balanced_accuracy:.4f}"
    )

    print(
        f"Participant accuracy: "
        f"{participant_accuracy:.4f}"
    )

    print(
        f"Participant macro-F1: "
        f"{participant_macro_f1:.4f}"
    )

    print(
        f"Participant balanced accuracy: "
        f"{participant_balanced_accuracy:.4f}"
    )

    # Save confusion matrices and classification reports.
    report_dir = (
        OUTPUT_DIR
        / dataset_name
        / model_name
        / f"fold_{fold_number}"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    window_cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
    )

    participant_cm = confusion_matrix(
        participant_true,
        participant_pred,
        labels=CLASS_LABELS,
    )

    class_names = [
        CLASS_NAMES[label]
        for label in CLASS_LABELS
    ]

    pd.DataFrame(
        window_cm,
        index=class_names,
        columns=class_names,
    ).to_csv(
        report_dir / f"{split_name}_window_confusion_matrix.csv"
    )

    pd.DataFrame(
        participant_cm,
        index=class_names,
        columns=class_names,
    ).to_csv(
        report_dir / f"{split_name}_participant_confusion_matrix.csv"
    )

    report = classification_report(
        participant_true,
        participant_pred,
        labels=CLASS_LABELS,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        report_dir / f"{split_name}_participant_classification_report.csv"
    )

    if split_name == "test":

        participant_df.to_csv(
            report_dir / "test_participant_predictions.csv",
            index=False,
        )

    return result


# ============================================================
# 11. RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    df,
    X,
    y,
    dataset_name,
    model_name,
    fold_assignments,
    fold_number,
):

    print_section(
        f"{dataset_name.upper()} | {model_name.upper()} | FOLD {fold_number}"
    )

    indices = get_split_indices(
        df,
        fold_assignments,
        fold_number,
    )

    train_indices = indices["train"]
    validation_indices = indices["validation"]
    test_indices = indices["test"]

    X_train = X[train_indices]
    y_train = y[train_indices]

    X_validation = X[validation_indices]
    y_validation = y[validation_indices]

    X_test = X[test_indices]
    y_test = y[test_indices]

    train_patients = df.iloc[
        train_indices
    ]["patient_id"].to_numpy()

    validation_patients = df.iloc[
        validation_indices
    ]["patient_id"].to_numpy()

    test_patients = df.iloc[
        test_indices
    ]["patient_id"].to_numpy()

    print("Training model:", model_name)

    model = build_model(model_name)

    model = train_model(
        model,
        model_name,
        X_train,
        y_train,
    )

    # Evaluate validation data.
    validation_predictions = model.predict(
        X_validation
    )

    validation_result = evaluate_predictions(
        y_validation,
        validation_predictions,
        validation_patients,
        model_name,
        dataset_name,
        fold_number,
        "validation",
    )

    # Evaluate held-out test data.
    test_predictions = model.predict(
        X_test
    )

    test_result = evaluate_predictions(
        y_test,
        test_predictions,
        test_patients,
        model_name,
        dataset_name,
        fold_number,
        "test",
    )

    return [
        validation_result,
        test_result,
    ]


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NEUROSCREEN - CLASSICAL MACHINE LEARNING")
    print("=" * 75)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    folds = load_fold_assignments()

    all_results = []

    model_names = [
        "random_forest",
        "linear_svm",
        "xgboost",
    ]

    total_experiments = (
        len(DATASETS) * len(model_names) * N_FOLDS
    )

    experiment_number = 0

    for dataset_name, filename in DATASETS.items():

        df, X, y, feature_columns = (
            load_feature_dataset(
                dataset_name,
                filename,
            )
        )

        verify_alignment(
            df,
            folds,
        )

        for model_name in model_names:

            for fold_number in range(1, N_FOLDS + 1):

                experiment_number += 1

                print(
                    f"\nEXPERIMENT "
                    f"{experiment_number}/{total_experiments}"
                )

                results = run_experiment(
                    df,
                    X,
                    y,
                    dataset_name,
                    model_name,
                    folds,
                    fold_number,
                )

                all_results.extend(results)

        # Release dataset arrays before loading next dataset.
        del X
        del y
        del df

    print_section("SAVING ALL EXPERIMENT RESULTS")

    results_df = pd.DataFrame(all_results)

    results_path = (
        OUTPUT_DIR
        / "all_fold_experiment_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    # Test results only.
    test_results = results_df[
        results_df["split"] == "test"
    ].copy()

    test_summary = (
        test_results
        .groupby(["dataset", "model"])
        .agg(
            folds=("fold", "nunique"),

            mean_window_macro_f1=(
                "window_macro_f1",
                "mean",
            ),

            std_window_macro_f1=(
                "window_macro_f1",
                "std",
            ),

            mean_window_balanced_accuracy=(
                "window_balanced_accuracy",
                "mean",
            ),

            mean_participant_macro_f1=(
                "participant_macro_f1",
                "mean",
            ),

            std_participant_macro_f1=(
                "participant_macro_f1",
                "std",
            ),

            mean_participant_balanced_accuracy=(
                "participant_balanced_accuracy",
                "mean",
            ),

            mean_participant_accuracy=(
                "participant_accuracy",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR
        / "test_performance_summary.csv"
    )

    test_summary.to_csv(
        summary_path,
        index=False,
    )

    print("\nTEST PERFORMANCE SUMMARY")

    print(
        test_summary.to_string(index=False)
    )

    metadata = {
        "project": "NeuroScreen",
        "dataset": "PADS",
        "folds": N_FOLDS,
        "experiments": total_experiments,
        "datasets": list(DATASETS.keys()),
        "models": model_names,
        "evaluation": [
            "window_accuracy",
            "window_macro_f1",
            "window_balanced_accuracy",
            "participant_accuracy",
            "participant_macro_f1",
            "participant_balanced_accuracy",
        ],
        "test_data_used_for_training": False,
        "feature_selection": False,
        "scaling": (
            "StandardScaler fitted inside the Linear SVM "
            "pipeline using training data only."
        ),
        "note": (
            "Initial fixed-configuration benchmark. "
            "Validation metrics are reported but not used "
            "for hyperparameter tuning. Test results are "
            "held-out evaluation results."
        ),
    }

    save_json(
        metadata,
        OUTPUT_DIR / "experiment_configuration.json",
    )

    print_section("CLASSICAL ML EXPERIMENTS COMPLETED")

    print("Total experiments:", total_experiments)
    print("Results:", results_path)
    print("Summary:", summary_path)
    print("Output directory:", OUTPUT_DIR)

    print(
        "\nThese results are research benchmarks, "
        "not clinical diagnostic validation."
    )


if __name__ == "__main__":
    main()
