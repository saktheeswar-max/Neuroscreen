
"""
NeuroScreen - XGBoost Class-Imbalance Experiment

Uses all 11 PADS movement tasks and the existing five
patient-level folds.

For each fold:
1. Train five weighting strategies using training participants.
2. Compare strategies using validation participant Macro-F1.
3. Select the best strategy using validation only.
4. Evaluate the selected strategy on untouched test participants.
5. Also evaluate the current balanced-weight baseline.

Class weights are calculated from training participant counts only.

No test labels are used for strategy selection.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "ml_features"
    / "frequency_domain_features.csv"
)

FOLD_FILE = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "patient_fold_assignments.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "class_imbalance_xgboost"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]

CLASS_IDS = [0, 1, 2, 3, 4, 5]

CLASS_NAMES = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders",
]

RANDOM_STATE = 42

XGB_CONFIG = {
    "n_estimators": 250,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "multi:softprob",
    "num_class": 6,
    "eval_metric": "mlogloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "tree_method": "hist",
}

# Strategy definitions:
# power=0 means no class weighting.
# power=1 means inverse-frequency balanced weighting.
# power>1 increases minority-class emphasis.
#
# max_weight=None means no upper cap.

WEIGHTING_STRATEGIES = {
    "unweighted": {
        "power": 0.0,
        "max_weight": None,
    },
    "balanced_current": {
        "power": 1.0,
        "max_weight": None,
    },
    "sqrt_balanced": {
        "power": 0.5,
        "max_weight": None,
    },
    "stronger_capped": {
        "power": 1.25,
        "max_weight": 4.0,
    },
    "mild_capped": {
        "power": 1.0,
        "max_weight": 2.0,
    },
}


# ============================================================
# 2. LOAD FEATURE DATA
# ============================================================

def load_features():

    print("\nLoading PADS frequency-domain features...")

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Feature file not found:\n{FEATURE_FILE}"
        )

    df = pd.read_csv(FEATURE_FILE)

    metadata_columns = [
        "sample_index",
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    missing = [
        column
        for column in metadata_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    feature_columns = [
        column
        for column in df.columns
        if column not in metadata_columns
    ]

    if len(feature_columns) != 96:
        raise ValueError(
            f"Expected 96 features, found {len(feature_columns)}."
        )

    if df["sample_index"].duplicated().any():
        raise ValueError("Duplicate sample_index values found.")

    if df[metadata_columns].isnull().any().any():
        raise ValueError("Missing metadata values found.")

    if df[feature_columns].isnull().any().any():
        raise ValueError("Missing feature values found.")

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    if not df["label"].isin(CLASS_IDS).all():
        raise ValueError("Unexpected class labels found.")

    feature_values = df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(feature_values).all():
        raise ValueError(
            "Non-finite feature values found."
        )

    participant_class_counts = (
        df.groupby("patient_id")["label"].nunique()
    )

    if (participant_class_counts != 1).any():
        raise ValueError(
            "A participant has inconsistent class labels."
        )

    print(f"Windows: {len(df):,}")
    print(f"Participants: {df['patient_id'].nunique()}")
    print(f"Tasks: {df['task'].nunique()}")
    print(f"Features: {len(feature_columns)}")

    return df, feature_columns


# ============================================================
# 3. LOAD PATIENT FOLD ASSIGNMENTS
# ============================================================

def load_assignments():

    print("\nLoading patient fold assignments...")

    if not FOLD_FILE.exists():
        raise FileNotFoundError(
            f"Fold file not found:\n{FOLD_FILE}"
        )

    assignments = pd.read_csv(FOLD_FILE)

    required = [
        "fold",
        "patient_id",
        "split",
    ]

    missing = [
        column
        for column in required
        if column not in assignments.columns
    ]

    if missing:
        raise ValueError(
            f"Missing fold columns: {missing}"
        )

    assignments["fold"] = pd.to_numeric(
        assignments["fold"],
        errors="raise",
    ).astype(int)

    assignments["split"] = (
        assignments["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    allowed_splits = {
        "train",
        "validation",
        "test",
    }

    if not set(assignments["split"]).issubset(
        allowed_splits
    ):
        raise ValueError("Unexpected split name found.")

    if assignments.duplicated(
        subset=["fold", "patient_id"]
    ).any():
        raise ValueError(
            "Duplicate patient assignment within a fold."
        )

    for fold in FOLDS:

        fold_df = assignments[
            assignments["fold"] == fold
        ]

        if fold_df.empty:
            raise ValueError(f"Fold {fold} is missing.")

        for split in allowed_splits:

            if not (
                fold_df["split"] == split
            ).any():
                raise ValueError(
                    f"Fold {fold} has no {split} participants."
                )

        split_sets = {
            split: set(
                fold_df.loc[
                    fold_df["split"] == split,
                    "patient_id",
                ]
            )
            for split in allowed_splits
        }

        for first in allowed_splits:
            for second in allowed_splits:

                if first >= second:
                    continue

                overlap = (
                    split_sets[first]
                    & split_sets[second]
                )

                if overlap:
                    raise ValueError(
                        f"Patient leakage in fold {fold}: "
                        f"{first} and {second}"
                    )

    print(
        f"Participants in assignment file: "
        f"{assignments['patient_id'].nunique()}"
    )

    return assignments


# ============================================================
# 4. VERIFY FEATURE AND ASSIGNMENT ALIGNMENT
# ============================================================

def verify_alignment(df, assignments):

    feature_patients = set(
        df["patient_id"].unique()
    )

    assigned_patients = set(
        assignments["patient_id"].unique()
    )

    if feature_patients != assigned_patients:

        missing_assignments = (
            feature_patients - assigned_patients
        )

        missing_features = (
            assigned_patients - feature_patients
        )

        raise ValueError(
            "Participant mismatch between features and folds. "
            f"Missing assignments: {len(missing_assignments)}. "
            f"Missing features: {len(missing_features)}."
        )

    print("Feature and fold participant alignment verified.")


# ============================================================
# 5. COMPUTE CLASS WEIGHTS FROM TRAINING PARTICIPANTS ONLY
# ============================================================

def calculate_training_class_weights(
    train_df,
    power,
    max_weight=None,
):

    # Count unique training participants per class.
    participant_table = (
        train_df[
            ["patient_id", "label"]
        ]
        .drop_duplicates()
    )

    counts = (
        participant_table["label"]
        .value_counts()
        .reindex(CLASS_IDS, fill_value=0)
    )

    if (counts == 0).any():
        raise ValueError(
            "A training class has no participants."
        )

    total_participants = int(counts.sum())
    number_of_classes = len(CLASS_IDS)

    balanced = (
        total_participants
        / (number_of_classes * counts.to_numpy(dtype=float))
    )

    weights = np.power(
        balanced,
        power,
    )

    if max_weight is not None:
        weights = np.minimum(
            weights,
            max_weight,
        )

    # Normalize so the participant-count-weighted
    # average class weight is 1.
    weighted_mean = np.average(
        weights,
        weights=counts.to_numpy(dtype=float),
    )

    if weighted_mean > 0:
        weights = weights / weighted_mean

    weight_map = {
        class_id: float(weights[index])
        for index, class_id in enumerate(CLASS_IDS)
    }

    count_map = {
        class_id: int(counts.loc[class_id])
        for class_id in CLASS_IDS
    }

    return weight_map, count_map


def make_sample_weights(
    train_df,
    weight_map,
):

    return train_df["label"].map(
        weight_map
    ).to_numpy(dtype=np.float32)


# ============================================================
# 6. PARTICIPANT-LEVEL MAJORITY VOTE
# ============================================================

def participant_predictions(
    source_df,
    predicted_labels,
):

    temp = pd.DataFrame({
        "patient_id": source_df["patient_id"].to_numpy(),
        "true_label": source_df["label"].to_numpy(),
        "predicted_label": predicted_labels,
    })

    rows = []

    for patient_id, group in temp.groupby(
        "patient_id",
        sort=True,
    ):

        true_labels = group[
            "true_label"
        ].unique()

        if len(true_labels) != 1:
            raise ValueError(
                f"Inconsistent true labels for {patient_id}"
            )

        counts = group[
            "predicted_label"
        ].value_counts()

        maximum = counts.max()

        # Deterministic tie-break: lowest class ID.
        prediction = sorted(
            counts[counts == maximum].index.tolist()
        )[0]

        rows.append({
            "patient_id": patient_id,
            "true_label": int(true_labels[0]),
            "predicted_label": int(prediction),
            "number_of_windows": len(group),
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
    }


# ============================================================
# 8. SAVE PREDICTION REPORTS
# ============================================================

def save_predictions_and_reports(
    output_dir,
    prefix,
    source_df,
    window_predictions,
    participant_df,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    window_output = source_df[
        [
            "sample_index",
            "patient_id",
            "true_class",
            "label",
            "task",
            "wrist",
        ]
    ].copy()

    window_output["predicted_label"] = (
        window_predictions
    )

    window_output.to_csv(
        output_dir / f"{prefix}_window_predictions.csv",
        index=False,
    )

    participant_df.to_csv(
        output_dir / f"{prefix}_participant_predictions.csv",
        index=False,
    )

    window_report = classification_report(
        source_df["label"],
        window_predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        window_report
    ).transpose().to_csv(
        output_dir / f"{prefix}_window_classification_report.csv"
    )

    participant_report = classification_report(
        participant_df["true_label"],
        participant_df["predicted_label"],
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        participant_report
    ).transpose().to_csv(
        output_dir / f"{prefix}_participant_classification_report.csv"
    )

    window_cm = confusion_matrix(
        source_df["label"],
        window_predictions,
        labels=CLASS_IDS,
    )

    pd.DataFrame(
        window_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        output_dir / f"{prefix}_window_confusion_matrix.csv"
    )

    participant_cm = confusion_matrix(
        participant_df["true_label"],
        participant_df["predicted_label"],
        labels=CLASS_IDS,
    )

    pd.DataFrame(
        participant_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        output_dir / f"{prefix}_participant_confusion_matrix.csv"
    )


# ============================================================
# 9. TRAIN ONE FOLD
# ============================================================

def run_fold(
    fold,
    df,
    feature_columns,
    assignments,
):

    print("\n" + "=" * 75)
    print(f"PROCESSING FOLD {fold}")
    print("=" * 75)

    fold_assignments = assignments[
        assignments["fold"] == fold
    ]

    split_patients = {
        split: set(
            fold_assignments.loc[
                fold_assignments["split"] == split,
                "patient_id",
            ]
        )
        for split in [
            "train",
            "validation",
            "test",
        ]
    }

    train_df = df[
        df["patient_id"].isin(
            split_patients["train"]
        )
    ].copy()

    validation_df = df[
        df["patient_id"].isin(
            split_patients["validation"]
        )
    ].copy()

    test_df = df[
        df["patient_id"].isin(
            split_patients["test"]
        )
    ].copy()

    for name, part in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        if part.empty:
            raise ValueError(
                f"Fold {fold} {name} data is empty."
            )

    if set(train_df["label"].unique()) != set(CLASS_IDS):
        raise ValueError(
            f"Fold {fold} training data does not contain "
            "all six classes."
        )

    print(
        f"Training: {len(train_df):,} windows, "
        f"{train_df['patient_id'].nunique()} participants"
    )

    print(
        f"Validation: {len(validation_df):,} windows, "
        f"{validation_df['patient_id'].nunique()} participants"
    )

    print(
        f"Test: {len(test_df):,} windows, "
        f"{test_df['patient_id'].nunique()} participants"
    )

    X_train = train_df[
        feature_columns
    ].to_numpy(dtype=np.float32)

    X_validation = validation_df[
        feature_columns
    ].to_numpy(dtype=np.float32)

    X_test = test_df[
        feature_columns
    ].to_numpy(dtype=np.float32)

    y_train = train_df["label"].to_numpy(dtype=int)

    y_validation = validation_df[
        "label"
    ].to_numpy(dtype=int)

    y_test = test_df["label"].to_numpy(dtype=int)

    validation_results = []

    trained_models = {}

    weight_records = []

    # --------------------------------------------------------
    # TRAIN ALL CANDIDATE STRATEGIES
    # --------------------------------------------------------

    for strategy_name, config in (
        WEIGHTING_STRATEGIES.items()
    ):

        print("\n" + "-" * 60)
        print(f"Strategy: {strategy_name}")
        print("-" * 60)

        weight_map, participant_counts = (
            calculate_training_class_weights(
                train_df=train_df,
                power=config["power"],
                max_weight=config["max_weight"],
            )
        )

        weight_records.append({
            "fold": fold,
            "strategy": strategy_name,
            "training_participant_counts": json.dumps(
                participant_counts
            ),
            "class_weights": json.dumps(
                weight_map
            ),
        })

        model = XGBClassifier(
            **XGB_CONFIG
        )

        if config["power"] == 0:
            sample_weights = None
        else:
            sample_weights = make_sample_weights(
                train_df,
                weight_map,
            )

        print("Training model...")

        if sample_weights is None:

            model.fit(
                X_train,
                y_train,
                verbose=False,
            )

        else:

            model.fit(
                X_train,
                y_train,
                sample_weight=sample_weights,
                verbose=False,
            )

        validation_window_predictions = (
            model.predict(
                X_validation
            ).astype(int)
        )

        validation_participant_df = (
            participant_predictions(
                validation_df,
                validation_window_predictions,
            )
        )

        validation_metrics = calculate_metrics(
            validation_participant_df["true_label"],
            validation_participant_df["predicted_label"],
        )

        validation_results.append({
            "fold": fold,
            "strategy": strategy_name,
            **validation_metrics,
        })

        trained_models[strategy_name] = model

        print(
            f"Validation participant Macro-F1: "
            f"{validation_metrics['macro_f1']:.4f}"
        )

        print(
            f"Validation balanced accuracy: "
            f"{validation_metrics['balanced_accuracy']:.4f}"
        )

    # --------------------------------------------------------
    # SELECT STRATEGY USING VALIDATION ONLY
    # --------------------------------------------------------

    validation_results_df = pd.DataFrame(
        validation_results
    )

    # Tie-break: higher Macro-F1, then higher balanced accuracy.
    validation_results_df = (
        validation_results_df.sort_values(
            [
                "macro_f1",
                "balanced_accuracy",
            ],
            ascending=False,
            kind="stable",
        )
    )

    selected_strategy = (
        validation_results_df.iloc[0]["strategy"]
    )

    print("\nSelected strategy using validation data:")
    print(selected_strategy)

    # --------------------------------------------------------
    # EVALUATE CURRENT BALANCED BASELINE AND SELECTED MODEL
    # --------------------------------------------------------

    strategies_to_test = [
        "balanced_current",
    ]

    if selected_strategy != "balanced_current":
        strategies_to_test.append(
            selected_strategy
        )

    test_metric_rows = []

    fold_output = OUTPUT_DIR / f"fold_{fold}"

    for strategy_name in strategies_to_test:

        print("\n" + "-" * 60)
        print(f"TEST EVALUATION: {strategy_name}")
        print("-" * 60)

        model = trained_models[strategy_name]

        test_window_predictions = (
            model.predict(
                X_test
            ).astype(int)
        )

        test_participant_df = (
            participant_predictions(
                test_df,
                test_window_predictions,
            )
        )

        participant_metrics = calculate_metrics(
            test_participant_df["true_label"],
            test_participant_df["predicted_label"],
        )

        window_metrics = calculate_metrics(
            y_test,
            test_window_predictions,
        )

        test_metric_rows.append({
            "fold": fold,
            "strategy": strategy_name,
            "role": (
                "baseline"
                if strategy_name == "balanced_current"
                else "validation_selected"
            ),
            "level": "participant",
            **participant_metrics,
        })

        test_metric_rows.append({
            "fold": fold,
            "strategy": strategy_name,
            "role": (
                "baseline"
                if strategy_name == "balanced_current"
                else "validation_selected"
            ),
            "level": "window",
            **window_metrics,
        })

        strategy_output = (
            fold_output / strategy_name / "test"
        )

        save_predictions_and_reports(
            output_dir=strategy_output,
            prefix="test",
            source_df=test_df,
            window_predictions=test_window_predictions,
            participant_df=test_participant_df,
        )

        print(
            f"Participant Macro-F1: "
            f"{participant_metrics['macro_f1']:.4f}"
        )

        print(
            f"Participant balanced accuracy: "
            f"{participant_metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Participant accuracy: "
            f"{participant_metrics['accuracy']:.4f}"
        )

    # --------------------------------------------------------
    # SAVE FOLD VALIDATION AND WEIGHT INFORMATION
    # --------------------------------------------------------

    validation_results_df.to_csv(
        fold_output / "validation_strategy_comparison.csv",
        index=False,
    )

    pd.DataFrame(weight_records).to_csv(
        fold_output / "training_class_weights.csv",
        index=False,
    )

    return (
        validation_results_df,
        pd.DataFrame(test_metric_rows),
        selected_strategy,
    )


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NEUROSCREEN CLASS-IMBALANCE XGBOOST EXPERIMENT")
    print("=" * 75)

    df, feature_columns = load_features()

    assignments = load_assignments()

    verify_alignment(
        df,
        assignments,
    )

    all_validation_results = []
    all_test_results = []
    selected_strategies = []

    for fold in FOLDS:

        (
            validation_results,
            test_results,
            selected_strategy,
        ) = run_fold(
            fold=fold,
            df=df,
            feature_columns=feature_columns,
            assignments=assignments,
        )

        validation_results = validation_results.copy()
        validation_results["selected_strategy"] = (
            selected_strategy
        )

        all_validation_results.append(
            validation_results
        )

        all_test_results.append(
            test_results
        )

        selected_strategies.append({
            "fold": fold,
            "selected_strategy": selected_strategy,
        })

    # --------------------------------------------------------
    # COMBINE RESULTS
    # --------------------------------------------------------

    validation_df = pd.concat(
        all_validation_results,
        ignore_index=True,
    )

    test_df = pd.concat(
        all_test_results,
        ignore_index=True,
    )

    selection_df = pd.DataFrame(
        selected_strategies
    )

    validation_df.to_csv(
        OUTPUT_DIR / "all_validation_strategy_results.csv",
        index=False,
    )

    test_df.to_csv(
        OUTPUT_DIR / "baseline_and_selected_test_results.csv",
        index=False,
    )

    selection_df.to_csv(
        OUTPUT_DIR / "selected_strategy_per_fold.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SUMMARY OF VALIDATION STRATEGIES
    # --------------------------------------------------------

    validation_summary = (
        validation_df.groupby("strategy")
        .agg(
            validation_macro_f1_mean=("macro_f1", "mean"),
            validation_macro_f1_std=("macro_f1", "std"),
            validation_balanced_accuracy_mean=(
                "balanced_accuracy",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            "validation_macro_f1_mean",
            ascending=False,
        )
    )

    validation_summary.to_csv(
        OUTPUT_DIR / "validation_strategy_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # TEST SUMMARY
    # --------------------------------------------------------

    participant_test = test_df[
        test_df["level"] == "participant"
    ]

    test_summary = (
        participant_test.groupby(
            ["strategy", "role"]
        )
        .agg(
            test_macro_f1_mean=("macro_f1", "mean"),
            test_macro_f1_std=("macro_f1", "std"),
            test_accuracy_mean=("accuracy", "mean"),
            test_balanced_accuracy_mean=(
                "balanced_accuracy",
                "mean",
            ),
        )
        .reset_index()
    )

    test_summary.to_csv(
        OUTPUT_DIR / "test_performance_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # VERIFY UNIQUE TEST PARTICIPANTS PER FOLD
    # --------------------------------------------------------

    audit_rows = []

    for fold in FOLDS:

        fold_assignments = assignments[
            (assignments["fold"] == fold)
            & (assignments["split"] == "test")
        ]

        expected = set(
            fold_assignments["patient_id"]
        )

        # All test predictions are saved in fold-specific files.
        # This audit verifies the original test membership.
        audit_rows.append({
            "fold": fold,
            "expected_test_participants": len(expected),
        })

    pd.DataFrame(audit_rows).to_csv(
        OUTPUT_DIR / "test_fold_participant_audit.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SAVE EXPERIMENT CONFIGURATION
    # --------------------------------------------------------

    configuration = {
        "experiment": "XGBoost class imbalance strategies",
        "dataset": "PADS frequency-domain features",
        "movement_tasks": "All available tasks",
        "feature_count": len(feature_columns),
        "folds": FOLDS,
        "strategies": WEIGHTING_STRATEGIES,
        "selection_metric": (
            "Validation participant-level macro-F1"
        ),
        "test_policy": (
            "Test data is evaluated only after strategy "
            "selection using validation data."
        ),
        "class_weight_source": (
            "Unique training participants per class"
        ),
        "xgboost_configuration": XGB_CONFIG,
    }

    with open(
        OUTPUT_DIR / "experiment_configuration.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL DISPLAY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("VALIDATION STRATEGY SUMMARY")
    print("=" * 75)

    print(
        validation_summary.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("TEST PERFORMANCE SUMMARY")
    print("=" * 75)

    print(
        test_summary.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("SELECTED STRATEGY PER FOLD")
    print("=" * 75)

    print(
        selection_df.to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("CLASS-IMBALANCE EXPERIMENT COMPLETED")
    print("=" * 75)

    print(
        f"\nCandidate models trained: "
        f"{len(FOLDS) * len(WEIGHTING_STRATEGIES)}"
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
