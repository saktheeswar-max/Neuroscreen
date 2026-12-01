
"""
NeuroScreen - Task-Specific XGBoost Experiments

Experiments:
1. All 11 movement tasks (baseline)
2. Four selected tasks combined
3. CrossArms only
4. LiftHold only
5. StretchHold only
6. HoldWeight only

Evaluation:
- Existing five patient-level folds
- Window-level metrics
- Participant-level majority-vote metrics
- Per-class classification reports
- Confusion matrices
- Validation and test results kept separate

No test data is used for model fitting or feature selection.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. PATHS AND CONFIGURATION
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

FOLD_ASSIGNMENT_FILE = (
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
    / "task_specific_xgboost"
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

SELECTED_TASKS = [
    "CrossArms",
    "LiftHold",
    "StretchHold",
    "HoldWeight",
]

RANDOM_STATE = 42

# Keep the XGBoost configuration consistent across experiments.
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


# ============================================================
# 2. EXPERIMENT DEFINITIONS
# ============================================================

EXPERIMENTS = {
    "baseline_all_11_tasks": None,

    "selected_four_tasks": SELECTED_TASKS,

    "crossarms_only": ["CrossArms"],

    "lifthold_only": ["LiftHold"],

    "stretchhold_only": ["StretchHold"],

    "holdweight_only": ["HoldWeight"],
}


# ============================================================
# 3. LOAD AND VALIDATE FEATURE DATA
# ============================================================

def load_feature_data():

    print("\nLoading frequency-domain features...")

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Feature file not found:\n{FEATURE_FILE}"
        )

    df = pd.read_csv(FEATURE_FILE)

    required_columns = [
        "sample_index",
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing feature metadata columns: {missing}"
        )

    feature_columns = [
        column
        for column in df.columns
        if column not in required_columns
    ]

    if len(feature_columns) != 96:
        raise ValueError(
            f"Expected 96 frequency features, "
            f"but found {len(feature_columns)}."
        )

    if df["sample_index"].duplicated().any():
        raise ValueError(
            "Duplicate sample_index values found."
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing metadata values found."
        )

    if df[feature_columns].isnull().any().any():
        raise ValueError(
            "Missing feature values found."
        )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    if not df["label"].isin(CLASS_IDS).all():
        raise ValueError(
            "Unexpected numeric class labels found."
        )

    if not np.isfinite(
        df[feature_columns].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Infinite or non-finite feature values found."
        )

    # Each participant must have one consistent class.
    label_counts = (
        df.groupby("patient_id")["label"].nunique()
    )

    if (label_counts != 1).any():
        raise ValueError(
            "Some participants have inconsistent class labels."
        )

    print(f"Windows: {len(df):,}")
    print(f"Participants: {df['patient_id'].nunique()}")
    print(f"Tasks: {df['task'].nunique()}")
    print(f"Features: {len(feature_columns)}")

    print("\nAvailable tasks:")

    for task in sorted(df["task"].unique()):
        print(f"  - {task}")

    return df, feature_columns


# ============================================================
# 4. LOAD EXISTING PATIENT FOLD ASSIGNMENTS
# ============================================================

def load_fold_assignments():

    print("\nLoading existing patient fold assignments...")

    if not FOLD_ASSIGNMENT_FILE.exists():
        raise FileNotFoundError(
            f"Fold assignment file not found:\n"
            f"{FOLD_ASSIGNMENT_FILE}"
        )

    assignments = pd.read_csv(FOLD_ASSIGNMENT_FILE)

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
            f"Missing fold assignment columns: {missing}"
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

    expected_splits = {
        "train",
        "validation",
        "test",
    }

    if not set(assignments["split"]).issubset(
        expected_splits
    ):
        raise ValueError(
            "Unexpected split names found: "
            f"{assignments['split'].unique().tolist()}"
        )

    if assignments.duplicated(
        subset=["fold", "patient_id"]
    ).any():
        raise ValueError(
            "Duplicate patient assignment within a fold."
        )

    if not set(assignments["fold"].unique()).issuperset(
        set(FOLDS)
    ):
        raise ValueError(
            "One or more expected folds are missing."
        )

    print(
        f"Unique participants: "
        f"{assignments['patient_id'].nunique()}"
    )

    for fold in FOLDS:

        fold_df = assignments[
            assignments["fold"] == fold
        ]

        print(
            f"Fold {fold}: "
            f"{fold_df['split'].value_counts().to_dict()}"
        )

    return assignments


# ============================================================
# 5. VERIFY DATASET AND FOLD ALIGNMENT
# ============================================================

def verify_dataset_assignments(df, assignments):

    feature_patients = set(
        df["patient_id"].unique()
    )

    assignment_patients = set(
        assignments["patient_id"].unique()
    )

    missing_from_assignments = (
        feature_patients - assignment_patients
    )

    missing_from_features = (
        assignment_patients - feature_patients
    )

    if missing_from_assignments:
        raise ValueError(
            "Feature dataset contains participants missing "
            "from fold assignments: "
            f"{len(missing_from_assignments)}"
        )

    if missing_from_features:
        raise ValueError(
            "Fold assignments contain participants missing "
            "from feature dataset: "
            f"{len(missing_from_features)}"
        )

    # Check each fold for patient-level separation.
    for fold in FOLDS:

        fold_df = assignments[
            assignments["fold"] == fold
        ]

        split_sets = {}

        for split in ["train", "validation", "test"]:

            split_sets[split] = set(
                fold_df.loc[
                    fold_df["split"] == split,
                    "patient_id",
                ]
            )

        names = list(split_sets.keys())

        for i in range(len(names)):
            for j in range(i + 1, len(names)):

                overlap = (
                    split_sets[names[i]]
                    & split_sets[names[j]]
                )

                if overlap:
                    raise ValueError(
                        f"Patient leakage in fold {fold}: "
                        f"{names[i]} and {names[j]}"
                    )

        for split, patients in split_sets.items():

            if not patients:
                raise ValueError(
                    f"Fold {fold} has an empty {split} split."
                )

    print(
        "\nDataset and patient-level fold assignments "
        "successfully verified."
    )


# ============================================================
# 6. PARTICIPANT-LEVEL MAJORITY VOTING
# ============================================================

def aggregate_participant_predictions(
    df,
    predicted_labels,
):

    prediction_df = pd.DataFrame({
        "patient_id": df["patient_id"].to_numpy(),
        "true_label": df["label"].to_numpy(),
        "predicted_label": predicted_labels,
    })

    rows = []

    for patient_id, group in prediction_df.groupby(
        "patient_id",
        sort=True,
    ):

        true_labels = group["true_label"].unique()

        if len(true_labels) != 1:
            raise ValueError(
                f"Inconsistent true labels for {patient_id}"
            )

        counts = group[
            "predicted_label"
        ].value_counts()

        # In a tie, select the smallest class ID.
        max_count = counts.max()

        tied_labels = sorted(
            counts[counts == max_count].index.tolist()
        )

        participant_prediction = tied_labels[0]

        rows.append({
            "patient_id": patient_id,
            "true_label": int(true_labels[0]),
            "predicted_label": int(
                participant_prediction
            ),
            "number_of_windows": len(group),
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "participants_or_windows": len(y_true),

        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),
    }


# ============================================================
# 8. SAVE EVALUATION OUTPUTS
# ============================================================

def save_evaluation_outputs(
    output_dir,
    split_name,
    window_df,
    window_predictions,
    participant_predictions,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Window-level predictions.
    window_output = window_df[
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
        output_dir
        / f"{split_name}_window_predictions.csv",
        index=False,
    )

    # Participant-level predictions.
    participant_predictions.to_csv(
        output_dir
        / f"{split_name}_participant_predictions.csv",
        index=False,
    )

    # Window-level classification report.
    window_report = classification_report(
        window_df["label"],
        window_predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(window_report).transpose().to_csv(
        output_dir
        / f"{split_name}_window_classification_report.csv"
    )

    # Participant-level classification report.
    participant_report = classification_report(
        participant_predictions["true_label"],
        participant_predictions["predicted_label"],
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(participant_report).transpose().to_csv(
        output_dir
        / f"{split_name}_participant_classification_report.csv"
    )

    # Window confusion matrix.
    window_cm = confusion_matrix(
        window_df["label"],
        window_predictions,
        labels=CLASS_IDS,
    )

    pd.DataFrame(
        window_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        output_dir
        / f"{split_name}_window_confusion_matrix.csv"
    )

    # Participant confusion matrix.
    participant_cm = confusion_matrix(
        participant_predictions["true_label"],
        participant_predictions["predicted_label"],
        labels=CLASS_IDS,
    )

    pd.DataFrame(
        participant_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        output_dir
        / f"{split_name}_participant_confusion_matrix.csv"
    )


# ============================================================
# 9. TRAIN AND EVALUATE ONE EXPERIMENT
# ============================================================

def run_experiment(
    experiment_name,
    selected_tasks,
    df,
    feature_columns,
    assignments,
):

    print("\n" + "=" * 75)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 75)

    if selected_tasks is None:

        experiment_df = df.copy()

        print("Tasks: all available movement tasks")

    else:

        missing_tasks = (
            set(selected_tasks)
            - set(df["task"].unique())
        )

        if missing_tasks:
            raise ValueError(
                f"Missing selected tasks: {missing_tasks}"
            )

        experiment_df = df[
            df["task"].isin(selected_tasks)
        ].copy()

        print(f"Tasks: {selected_tasks}")

    print(
        f"Windows available: {len(experiment_df):,}"
    )

    experiment_output = (
        OUTPUT_DIR / experiment_name
    )

    fold_metric_rows = []

    all_test_participant_predictions = []

    all_test_window_predictions = []

    for fold in FOLDS:

        print("\n" + "-" * 65)
        print(f"{experiment_name} - FOLD {fold}")
        print("-" * 65)

        fold_assignments = assignments[
            assignments["fold"] == fold
        ]

        split_patients = {}

        for split in ["train", "validation", "test"]:

            split_patients[split] = set(
                fold_assignments.loc[
                    fold_assignments["split"] == split,
                    "patient_id",
                ]
            )

        # Filter data using patient-level assignments.
        train_df = experiment_df[
            experiment_df["patient_id"].isin(
                split_patients["train"]
            )
        ].copy()

        validation_df = experiment_df[
            experiment_df["patient_id"].isin(
                split_patients["validation"]
            )
        ].copy()

        test_df = experiment_df[
            experiment_df["patient_id"].isin(
                split_patients["test"]
            )
        ].copy()

        if (
            train_df.empty
            or validation_df.empty
            or test_df.empty
        ):
            raise ValueError(
                f"Empty dataset split in fold {fold}."
            )

        y_train = train_df["label"].to_numpy()

        y_validation = validation_df[
            "label"
        ].to_numpy()

        y_test = test_df["label"].to_numpy()

        # All six classes must be present in training.
        if set(np.unique(y_train)) != set(CLASS_IDS):
            raise ValueError(
                f"Training split in fold {fold} does not "
                "contain all six classes."
            )

        # Extract feature matrices.
        X_train = train_df[
            feature_columns
        ].to_numpy(dtype=np.float32)

        X_validation = validation_df[
            feature_columns
        ].to_numpy(dtype=np.float32)

        X_test = test_df[
            feature_columns
        ].to_numpy(dtype=np.float32)

        # Balanced window-level training weights.
        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )

        # Create a fresh model for every fold.
        model = XGBClassifier(
            **XGB_CONFIG
        )

        print(
            f"Training windows: {len(train_df):,}"
        )

        print(
            f"Validation windows: {len(validation_df):,}"
        )

        print(
            f"Test windows: {len(test_df):,}"
        )

        print("Training XGBoost...")

        # Validation and test data are not used in fitting.
        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights,
            verbose=False,
        )

        # ----------------------------------------------------
        # VALIDATION PREDICTIONS
        # ----------------------------------------------------

        print("Evaluating validation data...")

        validation_predictions = model.predict(
            X_validation
        ).astype(int)

        validation_participant_predictions = (
            aggregate_participant_predictions(
                validation_df,
                validation_predictions,
            )
        )

        # ----------------------------------------------------
        # TEST PREDICTIONS
        # ----------------------------------------------------

        print("Evaluating test data...")

        test_predictions = model.predict(
            X_test
        ).astype(int)

        test_participant_predictions = (
            aggregate_participant_predictions(
                test_df,
                test_predictions,
            )
        )

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        validation_window_metrics = calculate_metrics(
            y_validation,
            validation_predictions,
        )

        validation_participant_metrics = calculate_metrics(
            validation_participant_predictions[
                "true_label"
            ].to_numpy(),
            validation_participant_predictions[
                "predicted_label"
            ].to_numpy(),
        )

        test_window_metrics = calculate_metrics(
            y_test,
            test_predictions,
        )

        test_participant_metrics = calculate_metrics(
            test_participant_predictions[
                "true_label"
            ].to_numpy(),
            test_participant_predictions[
                "predicted_label"
            ].to_numpy(),
        )

        # ----------------------------------------------------
        # SAVE FOLD OUTPUTS
        # ----------------------------------------------------

        fold_output = (
            experiment_output / f"fold_{fold}"
        )

        save_evaluation_outputs(
            fold_output / "validation",
            "validation",
            validation_df,
            validation_predictions,
            validation_participant_predictions,
        )

        save_evaluation_outputs(
            fold_output / "test",
            "test",
            test_df,
            test_predictions,
            test_participant_predictions,
        )

        # ----------------------------------------------------
        # STORE METRICS
        # ----------------------------------------------------

        for level, metrics in [
            (
                "window",
                validation_window_metrics,
            ),
            (
                "participant",
                validation_participant_metrics,
            ),
            (
                "window",
                test_window_metrics,
            ),
            (
                "participant",
                test_participant_metrics,
            ),
        ]:

            if level == "window":

                split_name = (
                    "validation"
                    if metrics is validation_window_metrics
                    else "test"
                )

            else:

                split_name = (
                    "validation"
                    if metrics is validation_participant_metrics
                    else "test"
                )

            fold_metric_rows.append({

                "experiment": experiment_name,

                "fold": fold,

                "split": split_name,

                "level": level,

                **metrics,

            })

        test_participant_predictions = (
            test_participant_predictions.copy()
        )

        test_participant_predictions["fold"] = fold

        test_participant_predictions["experiment"] = (
            experiment_name
        )

        all_test_participant_predictions.append(
            test_participant_predictions
        )

        test_window_output = test_df[
            [
                "sample_index",
                "patient_id",
                "true_class",
                "label",
                "task",
                "wrist",
            ]
        ].copy()

        test_window_output["predicted_label"] = (
            test_predictions
        )

        test_window_output["fold"] = fold

        test_window_output["experiment"] = (
            experiment_name
        )

        all_test_window_predictions.append(
            test_window_output
        )

        print("\nParticipant-level test results:")

        print(
            f"Accuracy: "
            f"{test_participant_metrics['accuracy']:.4f}"
        )

        print(
            f"Macro-F1: "
            f"{test_participant_metrics['macro_f1']:.4f}"
        )

        print(
            f"Balanced accuracy: "
            f"{test_participant_metrics['balanced_accuracy']:.4f}"
        )

    # --------------------------------------------------------
    # SAVE EXPERIMENT-WIDE OUTPUTS
    # --------------------------------------------------------

    fold_metrics_df = pd.DataFrame(
        fold_metric_rows
    )

    fold_metrics_df.to_csv(
        experiment_output / "fold_metrics.csv",
        index=False,
    )

    participant_predictions_df = pd.concat(
        all_test_participant_predictions,
        ignore_index=True,
    )

    participant_predictions_df.to_csv(
        experiment_output
        / "all_test_participant_predictions.csv",
        index=False,
    )

    window_predictions_df = pd.concat(
        all_test_window_predictions,
        ignore_index=True,
    )

    window_predictions_df.to_csv(
        experiment_output
        / "all_test_window_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # VERIFY TEST PARTICIPANT UNIQUENESS
    # --------------------------------------------------------

    unique_test_participants = (
        participant_predictions_df["patient_id"].nunique()
    )

    total_test_records = len(
        participant_predictions_df
    )

    if unique_test_participants != total_test_records:

        raise ValueError(
            f"Repeated test participants detected in "
            f"{experiment_name}: "
            f"{total_test_records} records, "
            f"{unique_test_participants} unique participants."
        )

    # --------------------------------------------------------
    # EXPERIMENT SUMMARY
    # --------------------------------------------------------

    test_participant_metrics_df = fold_metrics_df[
        (fold_metrics_df["split"] == "test")
        & (fold_metrics_df["level"] == "participant")
    ]

    test_window_metrics_df = fold_metrics_df[
        (fold_metrics_df["split"] == "test")
        & (fold_metrics_df["level"] == "window")
    ]

    summary = {

        "experiment": experiment_name,

        "tasks": (
            "ALL"
            if selected_tasks is None
            else "; ".join(selected_tasks)
        ),

        "participant_count": unique_test_participants,

        "participant_macro_f1_mean": (
            test_participant_metrics_df[
                "macro_f1"
            ].mean()
        ),

        "participant_macro_f1_std": (
            test_participant_metrics_df[
                "macro_f1"
            ].std(ddof=1)
        ),

        "participant_accuracy_mean": (
            test_participant_metrics_df[
                "accuracy"
            ].mean()
        ),

        "participant_balanced_accuracy_mean": (
            test_participant_metrics_df[
                "balanced_accuracy"
            ].mean()
        ),

        "window_macro_f1_mean": (
            test_window_metrics_df[
                "macro_f1"
            ].mean()
        ),

        "window_accuracy_mean": (
            test_window_metrics_df[
                "accuracy"
            ].mean()
        ),

    }

    with open(
        experiment_output / "experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print(
        f"\nCompleted experiment: {experiment_name}"
    )

    return fold_metrics_df, summary


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "NEUROSCREEN TASK-SPECIFIC XGBOOST EXPERIMENTS"
    )

    print("=" * 75)

    print("\nPlanned experiments:")

    for index, name in enumerate(
        EXPERIMENTS,
        start=1,
    ):

        print(f"{index}. {name}")

    df, feature_columns = load_feature_data()

    assignments = load_fold_assignments()

    verify_dataset_assignments(
        df,
        assignments,
    )

    all_fold_metrics = []

    all_experiment_summaries = []

    # --------------------------------------------------------
    # RUN SIX EXPERIMENTS
    # --------------------------------------------------------

    for experiment_name, selected_tasks in (
        EXPERIMENTS.items()
    ):

        fold_metrics, summary = run_experiment(
            experiment_name=experiment_name,
            selected_tasks=selected_tasks,
            df=df,
            feature_columns=feature_columns,
            assignments=assignments,
        )

        all_fold_metrics.append(
            fold_metrics
        )

        all_experiment_summaries.append(
            summary
        )

    # --------------------------------------------------------
    # SAVE GLOBAL RESULTS
    # --------------------------------------------------------

    combined_fold_metrics = pd.concat(
        all_fold_metrics,
        ignore_index=True,
    )

    combined_summary = pd.DataFrame(
        all_experiment_summaries
    )

    combined_fold_metrics.to_csv(
        OUTPUT_DIR / "all_experiment_fold_metrics.csv",
        index=False,
    )

    combined_summary.to_csv(
        OUTPUT_DIR / "experiment_comparison_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PRINT FINAL COMPARISON
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("FINAL EXPERIMENT COMPARISON")

    print("=" * 75)

    display_columns = [
        "experiment",
        "participant_count",
        "participant_macro_f1_mean",
        "participant_macro_f1_std",
        "participant_accuracy_mean",
        "participant_balanced_accuracy_mean",
        "window_macro_f1_mean",
    ]

    print(
        combined_summary[
            display_columns
        ].to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("ALL EXPERIMENTS COMPLETED")

    print("=" * 75)

    print(f"\nTotal model fits: {len(EXPERIMENTS) * len(FOLDS)}")

    print(f"\nResults saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
