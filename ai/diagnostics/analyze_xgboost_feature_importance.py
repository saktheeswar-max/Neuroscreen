
"""
NeuroScreen - XGBoost Frequency Feature Selection

Purpose:
1. Rank 96 frequency-domain features using XGBoost gain importance.
2. Evaluate different top-K feature sets on validation participants.
3. Select K using participant-level validation Macro-F1.
4. Retrain on train + validation participants.
5. Evaluate the selected model on untouched test participants.
6. Compare selected features against the all-96-feature baseline.

Feature selection never uses test data.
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

FEATURE_FILE = DATA_DIR / "frequency_domain_features.csv"
FOLD_FILE = DATA_DIR / "patient_fold_assignments.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "frequency_feature_selection"
)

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
CPU_WORKERS = 4

# Candidate feature counts.
TOP_K_VALUES = [10, 20, 30, 40, 50, 60, 75, 96]

# Same XGBoost configuration as the original
# train_pads_classical_ml.py experiment.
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
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def build_model():
    return XGBClassifier(**XGB_CONFIG)


def train_model(X, y):
    model = build_model()

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y,
    )

    model.fit(
        X,
        y,
        sample_weight=sample_weights,
        verbose=False,
    )

    return model


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    print_section("LOADING FREQUENCY FEATURE DATA")

    validate_file(FEATURE_FILE)
    validate_file(FOLD_FILE)

    df = pd.read_csv(FEATURE_FILE)
    folds = pd.read_csv(FOLD_FILE)

    required_metadata = set(METADATA_COLUMNS)

    missing = required_metadata - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing feature metadata columns: {sorted(missing)}"
        )

    required_fold_columns = {
        "fold",
        "patient_id",
        "condition",
        "label",
        "split",
    }

    missing = required_fold_columns - set(folds.columns)

    if missing:
        raise ValueError(
            f"Missing fold columns: {sorted(missing)}"
        )

    df["patient_id"] = df["patient_id"].astype(str)
    folds["patient_id"] = folds["patient_id"].astype(str)

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    feature_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    if len(feature_columns) != 96:
        raise ValueError(
            f"Expected 96 frequency features, found "
            f"{len(feature_columns)}."
        )

    X = df[feature_columns].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature dataset contains NaN or infinite values."
        )

    if not set(np.unique(y)).issubset(set(CLASS_LABELS)):
        raise ValueError("Unexpected class labels.")

    if df["sample_index"].duplicated().any():
        raise ValueError("Duplicate sample indices found.")

    if folds.duplicated(["fold", "patient_id"]).any():
        raise ValueError("Duplicate patient fold assignments.")

    if set(df["patient_id"].unique()) != set(
        folds["patient_id"].unique()
    ):
        raise ValueError(
            "Feature dataset and fold participants do not match."
        )

    if sorted(folds["fold"].unique()) != list(
        range(1, N_FOLDS + 1)
    ):
        raise ValueError("Expected folds 1 through 5.")

    if set(folds["split"].unique()) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("Unexpected fold split names.")

    print("Rows:", len(df))
    print("Participants:", df["patient_id"].nunique())
    print("Features:", len(feature_columns))
    print("Feature dataset:", FEATURE_FILE)
    print("Fold assignments:", FOLD_FILE)

    return df, folds, X, y, feature_columns


# ============================================================
# 4. GET PATIENT-LEVEL SPLITS
# ============================================================

def get_split_indices(df, folds, fold_number):

    current = folds[folds["fold"] == fold_number]

    patient_sets = {
        split: set(
            current.loc[
                current["split"] == split,
                "patient_id",
            ]
        )
        for split in ["train", "validation", "test"]
    }

    train_patients = patient_sets["train"]
    val_patients = patient_sets["validation"]
    test_patients = patient_sets["test"]

    if train_patients & val_patients:
        raise RuntimeError("Train/validation patient leakage.")

    if train_patients & test_patients:
        raise RuntimeError("Train/test patient leakage.")

    if val_patients & test_patients:
        raise RuntimeError("Validation/test patient leakage.")

    all_patients = (
        train_patients | val_patients | test_patients
    )

    if all_patients != set(df["patient_id"].unique()):
        raise RuntimeError(
            f"Missing participants in fold {fold_number}."
        )

    patient_ids = df["patient_id"].to_numpy()

    indices = {
        split: np.flatnonzero(
            np.isin(patient_ids, list(patients))
        )
        for split, patients in patient_sets.items()
    }

    print(
        f"\nFold {fold_number}: "
        f"train={len(train_patients)}, "
        f"validation={len(val_patients)}, "
        f"test={len(test_patients)} participants"
    )

    return indices


# ============================================================
# 5. FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(model, feature_columns):

    booster = model.get_booster()

    gain_scores = booster.get_score(
        importance_type="gain"
    )

    importance = []

    for index, feature_name in enumerate(feature_columns):

        model_feature_name = f"f{index}"

        importance.append({
            "feature": feature_name,
            "gain_importance": float(
                gain_scores.get(model_feature_name, 0.0)
            ),
        })

    importance_df = pd.DataFrame(importance)

    importance_df = importance_df.sort_values(
        "gain_importance",
        ascending=False,
    ).reset_index(drop=True)

    total_gain = importance_df["gain_importance"].sum()

    if total_gain > 0:
        importance_df["relative_importance"] = (
            importance_df["gain_importance"] / total_gain
        )
    else:
        importance_df["relative_importance"] = 0.0

    importance_df["importance_rank"] = (
        np.arange(1, len(importance_df) + 1)
    )

    return importance_df


# ============================================================
# 6. PARTICIPANT-LEVEL PREDICTIONS
# ============================================================

def make_participant_predictions(
    patient_ids,
    y_true,
    y_pred,
):

    data = pd.DataFrame({
        "patient_id": patient_ids,
        "true_label": y_true,
        "predicted_label": y_pred,
    })

    results = []

    for patient_id, group in data.groupby("patient_id"):

        true_labels = group["true_label"].unique()

        if len(true_labels) != 1:
            raise RuntimeError(
                f"Inconsistent true labels for {patient_id}"
            )

        votes = np.bincount(
            group["predicted_label"].to_numpy(),
            minlength=len(CLASS_LABELS),
        )

        results.append({
            "patient_id": patient_id,
            "true_label": int(true_labels[0]),
            "predicted_label": int(np.argmax(votes)),
            "number_of_windows": len(group),
        })

    return pd.DataFrame(results)


def calculate_metrics(participant_df):

    y_true = participant_df["true_label"].to_numpy()
    y_pred = participant_df["predicted_label"].to_numpy()

    return {
        "participants": len(participant_df),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),
    }


# ============================================================
# 7. SAVE TEST RESULTS
# ============================================================

def save_test_outputs(
    participant_df,
    output_dir,
    model_name,
    fold_number,
):

    output_dir.mkdir(parents=True, exist_ok=True)

    participant_df.to_csv(
        output_dir / f"{model_name}_participant_predictions.csv",
        index=False,
    )

    y_true = participant_df["true_label"].to_numpy()
    y_pred = participant_df["predicted_label"].to_numpy()

    class_names = [
        CLASS_NAMES[label] for label in CLASS_LABELS
    ]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    ).to_csv(
        output_dir / f"{model_name}_confusion_matrix.csv"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        output_dir / f"{model_name}_classification_report.csv"
    )


# ============================================================
# 8. RUN ONE FOLD
# ============================================================

def run_fold(
    df,
    folds,
    X,
    y,
    feature_columns,
    fold_number,
):

    print_section(f"FOLD {fold_number}: FEATURE SELECTION")

    indices = get_split_indices(
        df,
        folds,
        fold_number,
    )

    train_idx = indices["train"]
    val_idx = indices["validation"]
    test_idx = indices["test"]

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_val = X[val_idx]
    y_val = y[val_idx]

    X_test = X[test_idx]
    y_test = y[test_idx]

    train_patients = df.iloc[train_idx][
        "patient_id"
    ].to_numpy()

    val_patients = df.iloc[val_idx][
        "patient_id"
    ].to_numpy()

    test_patients = df.iloc[test_idx][
        "patient_id"
    ].to_numpy()

    fold_dir = OUTPUT_DIR / f"fold_{fold_number}"

    fold_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # A. Train full-feature model using training participants.
    # --------------------------------------------------------

    print("\nTraining initial 96-feature XGBoost model...")

    initial_model = train_model(X_train, y_train)

    importance_df = get_feature_importance(
        initial_model,
        feature_columns,
    )

    importance_df.to_csv(
        fold_dir / "feature_importance.csv",
        index=False,
    )

    ranked_features = importance_df[
        "feature"
    ].tolist()

    print("\nTop 15 features:")

    print(
        importance_df[
            ["importance_rank", "feature", "gain_importance"]
        ].head(15).to_string(index=False)
    )

    # --------------------------------------------------------
    # B. Evaluate full-feature baseline on validation.
    # --------------------------------------------------------

    full_val_predictions = initial_model.predict(X_val)

    full_val_df = make_participant_predictions(
        val_patients,
        y_val,
        full_val_predictions,
    )

    full_val_metrics = calculate_metrics(full_val_df)

    validation_results = [{
        "fold": fold_number,
        "feature_count": len(feature_columns),
        "feature_set": "all_96_baseline",
        **full_val_metrics,
    }]

    # --------------------------------------------------------
    # C. Test different top-K feature counts on validation.
    # --------------------------------------------------------

    selected_k = len(feature_columns)
    best_validation_f1 = full_val_metrics["macro_f1"]

    best_validation_metrics = full_val_metrics.copy()

    for k in TOP_K_VALUES:

        if k >= len(feature_columns):
            continue

        selected_features = ranked_features[:k]

        selected_indices = [
            feature_columns.index(feature)
            for feature in selected_features
        ]

        print(f"\nFold {fold_number}: testing top {k} features")

        candidate_model = train_model(
            X_train[:, selected_indices],
            y_train,
        )

        candidate_predictions = candidate_model.predict(
            X_val[:, selected_indices]
        )

        candidate_df = make_participant_predictions(
            val_patients,
            y_val,
            candidate_predictions,
        )

        metrics = calculate_metrics(candidate_df)

        validation_results.append({
            "fold": fold_number,
            "feature_count": k,
            "feature_set": f"top_{k}",
            **metrics,
        })

        print(
            f"Validation Macro-F1: {metrics['macro_f1']:.4f} | "
            f"Balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )

        if metrics["macro_f1"] > best_validation_f1:
            best_validation_f1 = metrics["macro_f1"]
            selected_k = k
            best_validation_metrics = metrics.copy()

    # --------------------------------------------------------
    # D. Select feature count using validation only.
    # --------------------------------------------------------

    selected_features = ranked_features[:selected_k]

    print("\nSELECTED FEATURE COUNT:", selected_k)
    print(
        "Selected validation Macro-F1:",
        round(best_validation_f1, 4),
    )

    pd.DataFrame({
        "rank": range(1, selected_k + 1),
        "feature": selected_features,
    }).to_csv(
        fold_dir / "selected_features.csv",
        index=False,
    )

    # --------------------------------------------------------
    # E. Refit on train + validation participants.
    # --------------------------------------------------------

    print("\nRetraining selected model on train + validation...")

    train_val_idx = np.concatenate([
        train_idx,
        val_idx,
    ])

    X_train_val = X[train_val_idx]
    y_train_val = y[train_val_idx]

    selected_indices = [
        feature_columns.index(feature)
        for feature in selected_features
    ]

    selected_model = train_model(
        X_train_val[:, selected_indices],
        y_train_val,
    )

    # --------------------------------------------------------
    # F. Fit full-feature baseline on train + validation.
    # --------------------------------------------------------

    print("Retraining full-feature baseline...")

    baseline_model = train_model(
        X_train_val,
        y_train_val,
    )

    # --------------------------------------------------------
    # G. Final held-out test evaluation.
    # --------------------------------------------------------

    print("\nEvaluating untouched test participants...")

    selected_test_predictions = selected_model.predict(
        X_test[:, selected_indices]
    )

    selected_test_df = make_participant_predictions(
        test_patients,
        y_test,
        selected_test_predictions,
    )

    selected_test_metrics = calculate_metrics(
        selected_test_df
    )

    baseline_test_predictions = baseline_model.predict(
        X_test
    )

    baseline_test_df = make_participant_predictions(
        test_patients,
        y_test,
        baseline_test_predictions,
    )

    baseline_test_metrics = calculate_metrics(
        baseline_test_df
    )

    test_dir = fold_dir / "test"

    save_test_outputs(
        selected_test_df,
        test_dir,
        "selected_features",
        fold_number,
    )

    save_test_outputs(
        baseline_test_df,
        test_dir,
        "all_96_features",
        fold_number,
    )

    print("\nFOLD TEST RESULTS")

    print(
        f"Selected model: "
        f"features={selected_k}, "
        f"Macro-F1={selected_test_metrics['macro_f1']:.4f}, "
        f"Accuracy={selected_test_metrics['accuracy']:.4f}, "
        f"Balanced accuracy="
        f"{selected_test_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"96-feature baseline: "
        f"Macro-F1={baseline_test_metrics['macro_f1']:.4f}, "
        f"Accuracy={baseline_test_metrics['accuracy']:.4f}, "
        f"Balanced accuracy="
        f"{baseline_test_metrics['balanced_accuracy']:.4f}"
    )

    fold_summary = {
        "fold": fold_number,
        "selected_feature_count": selected_k,
        "selected_validation_macro_f1": best_validation_f1,
        "selected_test": selected_test_metrics,
        "baseline_test": baseline_test_metrics,
    }

    save_json(
        fold_summary,
        fold_dir / "fold_summary.json",
    )

    selected_result = {
        "fold": fold_number,
        "model": "selected_features",
        "feature_count": selected_k,
        **selected_test_metrics,
    }

    baseline_result = {
        "fold": fold_number,
        "model": "all_96_features",
        "feature_count": len(feature_columns),
        **baseline_test_metrics,
    }

    return validation_results, [
        selected_result,
        baseline_result,
    ], importance_df


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print_section(
        "NEUROSCREEN - XGBOOST FREQUENCY FEATURE SELECTION"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df, folds, X, y, feature_columns = load_data()

    all_validation_results = []
    all_test_results = []
    all_importance = []

    for fold_number in range(1, N_FOLDS + 1):

        validation_results, test_results, importance_df = (
            run_fold(
                df,
                folds,
                X,
                y,
                feature_columns,
                fold_number,
            )
        )

        all_validation_results.extend(validation_results)
        all_test_results.extend(test_results)

        importance_df = importance_df.copy()
        importance_df["fold"] = fold_number

        all_importance.append(importance_df)

    # --------------------------------------------------------
    # Save validation results.
    # --------------------------------------------------------

    validation_df = pd.DataFrame(
        all_validation_results
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation_feature_count_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save test results.
    # --------------------------------------------------------

    test_df = pd.DataFrame(all_test_results)

    test_df.to_csv(
        OUTPUT_DIR / "all_fold_test_results.csv",
        index=False,
    )

    test_summary = (
        test_df.groupby("model")
        .agg(
            folds=("fold", "nunique"),
            mean_feature_count=("feature_count", "mean"),
            mean_accuracy=("accuracy", "mean"),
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
        )
        .reset_index()
    )

    test_summary.to_csv(
        OUTPUT_DIR / "test_performance_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Aggregate importance across folds.
    # --------------------------------------------------------

    importance_all = pd.concat(
        all_importance,
        ignore_index=True,
    )

    importance_summary = (
        importance_all.groupby("feature")
        .agg(
            mean_gain=("gain_importance", "mean"),
            std_gain=("gain_importance", "std"),
            mean_relative_importance=(
                "relative_importance",
                "mean",
            ),
            folds_with_nonzero_importance=(
                "gain_importance",
                lambda values: int((values > 0).sum()),
            ),
        )
        .reset_index()
        .sort_values(
            "mean_gain",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance_summary["overall_rank"] = (
        np.arange(1, len(importance_summary) + 1)
    )

    importance_summary.to_csv(
        OUTPUT_DIR / "feature_importance_across_folds.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    print_section("FINAL TEST PERFORMANCE SUMMARY")

    print(test_summary.to_string(index=False))

    print_section("TOP 20 FEATURES ACROSS FIVE FOLDS")

    print(
        importance_summary.head(20).to_string(index=False)
    )

    configuration = {
        "project": "NeuroScreen",
        "dataset": "PADS",
        "feature_type": "frequency_domain",
        "number_of_features": len(feature_columns),
        "folds": N_FOLDS,
        "xgboost_configuration": XGB_CONFIG,
        "candidate_feature_counts": TOP_K_VALUES,
        "feature_importance": "XGBoost gain",
        "selection_metric": "Participant-level validation Macro-F1",
        "test_used_for_feature_selection": False,
        "final_training": "Training + validation participants",
        "evaluation": "Untouched test participants",
        "note": (
            "Feature-selection experiment. "
            "Research prototype results, not clinical validation."
        ),
    }

    save_json(
        configuration,
        OUTPUT_DIR / "experiment_configuration.json",
    )

    print_section("EXPERIMENT COMPLETED")

    print("Output directory:")
    print(OUTPUT_DIR)

    print("\nImportant output files:")
    print("- validation_feature_count_results.csv")
    print("- all_fold_test_results.csv")
    print("- test_performance_summary.csv")
    print("- feature_importance_across_folds.csv")
    print("- fold_1 through fold_5 feature importance and reports")

    print(
        "\nTest data was not used for feature selection."
    )


if __name__ == "__main__":
    main()
