
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_RESULTS_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "classical_ml"
    / "frequency_domain"
    / "xgboost"
)

OUTPUT_DIR = MODEL_RESULTS_DIR / "cross_fold_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOLDS = [1, 2, 3, 4, 5]

CLASS_NAMES = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders",
]

CLASS_IDS = list(range(len(CLASS_NAMES)))


# ============================================================
# LOAD PARTICIPANT PREDICTIONS
# ============================================================

def load_fold_predictions(fold_number):
    fold_dir = MODEL_RESULTS_DIR / f"fold_{fold_number}"

    prediction_file = (
        fold_dir / "test_participant_predictions.csv"
    )

    if not prediction_file.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {prediction_file}"
        )

    df = pd.read_csv(prediction_file)

    required_columns = {
        "patient_id",
        "true_label",
        "predicted_label",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Fold {fold_number} is missing columns: {missing}"
        )

    df["fold"] = fold_number

    df["true_label"] = pd.to_numeric(
        df["true_label"], errors="raise"
    ).astype(int)

    df["predicted_label"] = pd.to_numeric(
        df["predicted_label"], errors="raise"
    ).astype(int)

    if not df["true_label"].isin(CLASS_IDS).all():
        raise ValueError(
            f"Unexpected true labels in fold {fold_number}"
        )

    if not df["predicted_label"].isin(CLASS_IDS).all():
        raise ValueError(
            f"Unexpected predicted labels in fold {fold_number}"
        )

    if df["patient_id"].duplicated().any():
        raise ValueError(
            f"Duplicate patient IDs within fold {fold_number}"
        )

    return df


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(df):
    y_true = df["true_label"].to_numpy()
    y_pred = df["predicted_label"].to_numpy()

    return {
        "participants": len(df),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():
    print("=" * 70)
    print("FIVE-FOLD PARTICIPANT-LEVEL XGBOOST ANALYSIS")
    print("=" * 70)

    all_predictions = []
    fold_metric_rows = []
    per_class_rows = []

    for fold_number in FOLDS:
        print(f"\nProcessing fold {fold_number}...")

        df = load_fold_predictions(fold_number)

        all_predictions.append(df)

        metrics = calculate_metrics(df)

        metrics["fold"] = fold_number
        fold_metric_rows.append(metrics)

        report = classification_report(
            df["true_label"],
            df["predicted_label"],
            labels=CLASS_IDS,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )

        for class_name in CLASS_NAMES:
            row = report[class_name]

            per_class_rows.append({
                "fold": fold_number,
                "class": class_name,
                "precision": row["precision"],
                "recall": row["recall"],
                "f1_score": row["f1-score"],
                "support": row["support"],
            })

        print(
            f"Participants: {metrics['participants']}"
        )
        print(
            f"Accuracy: {metrics['accuracy']:.4f}"
        )
        print(
            f"Macro-F1: {metrics['macro_f1']:.4f}"
        )
        print(
            f"Balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )

    # --------------------------------------------------------
    # COMBINE FOLD RESULTS
    # --------------------------------------------------------

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    fold_metrics = pd.DataFrame(fold_metric_rows)

    per_class = pd.DataFrame(per_class_rows)

    # --------------------------------------------------------
    # CHECK WHETHER TEST PARTICIPANTS REPEAT ACROSS FOLDS
    # --------------------------------------------------------

    patient_fold_counts = (
        predictions.groupby("patient_id")["fold"]
        .nunique()
        .reset_index(name="number_of_test_folds")
    )

    repeated_patients = patient_fold_counts[
        patient_fold_counts["number_of_test_folds"] > 1
    ]

    unique_patients = predictions["patient_id"].nunique()

    overlap_summary = {
        "total_test_participant_fold_records": len(predictions),
        "unique_test_participants": int(unique_patients),
        "participants_appearing_in_multiple_test_folds": int(
            len(repeated_patients)
        ),
        "test_fold_count_per_participant": (
            patient_fold_counts["number_of_test_folds"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
    }

    # --------------------------------------------------------
    # POOLED PARTICIPANT-FOLD RESULTS
    # --------------------------------------------------------

    pooled_report = classification_report(
        predictions["true_label"],
        predictions["predicted_label"],
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pooled_report_df = pd.DataFrame(pooled_report).transpose()

    pooled_cm = confusion_matrix(
        predictions["true_label"],
        predictions["predicted_label"],
        labels=CLASS_IDS,
    )

    pooled_cm_df = pd.DataFrame(
        pooled_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    # --------------------------------------------------------
    # FOLD MEAN AND STANDARD DEVIATION
    # --------------------------------------------------------

    metric_columns = [
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
    ]

    summary_rows = []

    for metric in metric_columns:
        summary_rows.append({
            "metric": metric,
            "mean_across_folds": fold_metrics[metric].mean(),
            "std_across_folds": fold_metrics[metric].std(ddof=1),
            "minimum": fold_metrics[metric].min(),
            "maximum": fold_metrics[metric].max(),
        })

    fold_summary = pd.DataFrame(summary_rows)

    # --------------------------------------------------------
    # PER-CLASS MEAN AND STANDARD DEVIATION
    # --------------------------------------------------------

    per_class_summary = (
        per_class.groupby("class")
        .agg(
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1_score", "mean"),
            f1_std=("f1_score", "std"),
            mean_support=("support", "mean"),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    predictions.to_csv(
        OUTPUT_DIR / "all_test_participant_predictions.csv",
        index=False,
    )

    fold_metrics.to_csv(
        OUTPUT_DIR / "fold_level_metrics.csv",
        index=False,
    )

    fold_summary.to_csv(
        OUTPUT_DIR / "five_fold_metric_summary.csv",
        index=False,
    )

    per_class.to_csv(
        OUTPUT_DIR / "per_class_metrics_by_fold.csv",
        index=False,
    )

    per_class_summary.to_csv(
        OUTPUT_DIR / "per_class_five_fold_summary.csv",
        index=False,
    )

    pooled_report_df.to_csv(
        OUTPUT_DIR / "pooled_participant_classification_report.csv"
    )

    pooled_cm_df.to_csv(
        OUTPUT_DIR / "pooled_participant_confusion_matrix.csv"
    )

    patient_fold_counts.to_csv(
        OUTPUT_DIR / "participant_test_fold_overlap_audit.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "participant_overlap_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(overlap_summary, file, indent=4)

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FIVE-FOLD SUMMARY")
    print("=" * 70)

    print(fold_summary.to_string(index=False))

    print("\nPER-CLASS FIVE-FOLD SUMMARY")
    print("=" * 70)

    print(per_class_summary.to_string(index=False))

    print("\nTEST PARTICIPANT OVERLAP AUDIT")
    print("=" * 70)

    print(json.dumps(overlap_summary, indent=4))

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"Output directory:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
