from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "multiclass"
    / "unweighted_experiment"
    / "unweighted_fold_1_test_predictions.csv"
)

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "X_raw.npy"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "diagnostics"
    / "unweighted_experiment"
)

CLASS_NAMES = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders",
]

CHANNEL_NAMES = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

PROBABILITY_COLUMNS = [
    "prob_healthy",
    "prob_parkinsons",
    "prob_essential_tremor",
    "prob_atypical_parkinsonism",
    "prob_multiple_sclerosis",
    "prob_other_movement_disorders",
]

# Number of windows read from the memory-mapped array at once.
SIGNAL_BATCH_SIZE = 128

# ============================================================
# GENERAL HELPERS
# ============================================================


def save_csv(dataframe, filename):
    path = OUTPUT_DIR / filename
    dataframe.to_csv(path, index=False)
    print(f"[SAVED] {path}")


def save_json(data, filename):
    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)

    print(f"[SAVED] {path}")


def calculate_metrics(y_true, y_pred):
    if len(y_true) == 0:
        return {
            "samples": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
        }

    return {
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=list(range(len(CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=list(range(len(CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=list(range(len(CLASS_NAMES))),
                average="macro",
                zero_division=0,
            )
        ),
    }


def make_classification_report(y_true, y_pred):
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    rows = []

    for class_name in CLASS_NAMES:
        values = report[class_name]

        rows.append({
            "class": class_name,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1_score": values["f1-score"],
            "support": int(values["support"]),
        })

    return pd.DataFrame(rows)


def make_confusion_matrix(y_true, y_pred):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
    )

    return pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )


# ============================================================
# LOAD AND VALIDATE PREDICTIONS
# ============================================================


def load_predictions():
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found:\n{PREDICTIONS_PATH}"
        )

    df = pd.read_csv(PREDICTIONS_PATH)

    required_columns = [
        "sample_index",
        "patient_id",
        "true_label",
        "predicted_label",
        "true_class",
        "predicted_class",
        "task",
        "wrist",
        "max_probability",
        "prediction_entropy",
    ] + PROBABILITY_COLUMNS

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in prediction CSV: {missing}"
        )

    df["sample_index"] = pd.to_numeric(
        df["sample_index"],
        errors="raise",
    ).astype(int)

    df["true_label"] = pd.to_numeric(
        df["true_label"],
        errors="raise",
    ).astype(int)

    df["predicted_label"] = pd.to_numeric(
        df["predicted_label"],
        errors="raise",
    ).astype(int)

    if not df["true_label"].between(0, 5).all():
        raise ValueError("Invalid true_label values found.")

    if not df["predicted_label"].between(0, 5).all():
        raise ValueError("Invalid predicted_label values found.")

    if df["sample_index"].duplicated().any():
        raise ValueError(
            "Duplicate sample_index values found in predictions."
        )

    for column in PROBABILITY_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    probabilities = df[PROBABILITY_COLUMNS].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probability values found.")

    if (probabilities < -1e-6).any():
        raise ValueError("Negative probabilities found.")

    if (probabilities > 1.000001).any():
        raise ValueError("Probabilities greater than 1 found.")

    probability_sums = probabilities.sum(axis=1)

    if not np.allclose(
        probability_sums,
        1.0,
        atol=1e-3,
    ):
        warnings.warn(
            "Some probability rows do not sum to approximately 1.0."
        )

    print("\nPrediction file loaded successfully.")
    print(f"Test windows: {len(df)}")
    print(f"Unique participants: {df['patient_id'].nunique()}")

    return df


# ============================================================
# 1. OVERALL PERFORMANCE
# ============================================================


def analyze_overall_performance(df):
    print("\n========== OVERALL PERFORMANCE ==========")

    y_true = df["true_label"].to_numpy()
    y_pred = df["predicted_label"].to_numpy()

    metrics = calculate_metrics(y_true, y_pred)

    report = make_classification_report(y_true, y_pred)
    matrix = make_confusion_matrix(y_true, y_pred)

    prediction_counts = (
        df["predicted_class"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .rename_axis("class")
        .reset_index(name="prediction_count")
    )

    true_counts = (
        df["true_class"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .rename_axis("class")
        .reset_index(name="actual_count")
    )

    save_json(metrics, "overall_metrics.json")
    save_csv(report, "overall_classification_report.csv")
    save_csv(matrix.reset_index(names="actual_class"),
             "overall_confusion_matrix.csv")
    save_csv(prediction_counts, "prediction_counts.csv")
    save_csv(true_counts, "actual_class_counts.csv")

    print(json.dumps(metrics, indent=4))
    print("\nPrediction counts:")
    print(prediction_counts.to_string(index=False))


# ============================================================
# 2. TASK-LEVEL PERFORMANCE
# ============================================================


def analyze_by_group(df, group_column, prefix):
    print(f"\n========== PERFORMANCE BY {group_column.upper()} ==========")

    summary_rows = []
    class_rows = []

    for group_value, group_df in df.groupby(
        group_column,
        dropna=False,
    ):
        y_true = group_df["true_label"].to_numpy()
        y_pred = group_df["predicted_label"].to_numpy()

        metrics = calculate_metrics(y_true, y_pred)

        summary_rows.append({
            group_column: str(group_value),
            **metrics,
        })

        report = make_classification_report(y_true, y_pred)

        for _, row in report.iterrows():
            class_rows.append({
                group_column: str(group_value),
                **row.to_dict(),
            })

    summary_df = pd.DataFrame(summary_rows)
    class_df = pd.DataFrame(class_rows)

    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            "macro_f1",
            ascending=False,
            na_position="last",
        )

    save_csv(summary_df, f"{prefix}_summary.csv")
    save_csv(class_df, f"{prefix}_class_metrics.csv")

    print(summary_df.to_string(index=False))


# ============================================================
# 3. PARTICIPANT-LEVEL CONSISTENCY
# ============================================================


def analyze_participants(df):
    print("\n========== PARTICIPANT CONSISTENCY ==========")

    rows = []

    for patient_id, group in df.groupby("patient_id"):
        true_labels = group["true_label"].unique()

        if len(true_labels) != 1:
            warnings.warn(
                f"Patient {patient_id} has multiple true labels."
            )

        prediction_counts = (
            group["predicted_label"]
            .value_counts()
            .reindex(range(6), fill_value=0)
        )

        majority_label = int(prediction_counts.idxmax())

        majority_count = int(prediction_counts.max())

        rows.append({
            "patient_id": patient_id,
            "true_class": group["true_class"].iloc[0],
            "true_label": int(group["true_label"].mode().iloc[0]),
            "windows": int(len(group)),
            "unique_predicted_classes": int(
                group["predicted_label"].nunique()
            ),
            "majority_predicted_class": CLASS_NAMES[majority_label],
            "majority_predicted_label": majority_label,
            "majority_prediction_count": majority_count,
            "majority_prediction_fraction": (
                majority_count / len(group)
            ),
            "mean_max_probability": float(
                group["max_probability"].mean()
            ),
            "mean_prediction_entropy": float(
                group["prediction_entropy"].mean()
            ),
            "correct_window_fraction": float(
                (group["true_label"] == group["predicted_label"]).mean()
            ),
        })

    patient_df = pd.DataFrame(rows)

    save_csv(
        patient_df,
        "participant_consistency.csv",
    )

    patient_metrics = calculate_metrics(
        patient_df["true_label"].to_numpy(),
        patient_df["majority_predicted_label"].to_numpy(),
    )

    save_json(
        patient_metrics,
        "participant_majority_vote_metrics.json",
    )

    print(json.dumps(patient_metrics, indent=4))

    print("\nMost consistently predicted participants:")
    print(
        patient_df.sort_values(
            "majority_prediction_fraction",
            ascending=False,
        ).head(10).to_string(index=False)
    )


# ============================================================
# 4. CLASS PROBABILITY ANALYSIS
# ============================================================


def analyze_probabilities(df):
    print("\n========== CLASS PROBABILITIES ==========")

    probability_summary = (
        df.groupby("true_class")[PROBABILITY_COLUMNS]
        .agg(["mean", "std", "median"])
    )

    probability_summary.columns = [
        f"{class_name}_{statistic}"
        for class_name, statistic in probability_summary.columns
    ]

    probability_summary = probability_summary.reset_index()

    save_csv(
        probability_summary,
        "probability_summary_by_actual_class.csv",
    )

    confidence_summary = (
        df.groupby("true_class")
        .agg(
            windows=("sample_index", "count"),
            mean_max_probability=("max_probability", "mean"),
            median_max_probability=("max_probability", "median"),
            mean_entropy=("prediction_entropy", "mean"),
            median_entropy=("prediction_entropy", "median"),
        )
        .reset_index()
    )

    save_csv(
        confidence_summary,
        "confidence_summary_by_actual_class.csv",
    )

    print(probability_summary.to_string(index=False))
    print("\nConfidence summary:")
    print(confidence_summary.to_string(index=False))


# ============================================================
# 5. RAW SIGNAL STATISTICS
# ============================================================


def analyze_raw_signals(df):
    print("\n========== RAW SIGNAL STATISTICS ==========")

    if not RAW_DATA_PATH.exists():
        print(
            "[WARNING] X_raw.npy not found. "
            "Skipping raw signal statistics."
        )
        return

    X = np.load(
        RAW_DATA_PATH,
        mmap_mode="r",
    )

    print(f"Raw sequence shape: {X.shape}")
    print(f"Raw sequence dtype: {X.dtype}")

    if X.ndim != 3:
        raise ValueError(
            "Expected X_raw.npy to have shape (windows, samples, channels)."
        )

    if X.shape[2] != len(CHANNEL_NAMES):
        raise ValueError(
            f"Expected {len(CHANNEL_NAMES)} channels, "
            f"but found {X.shape[2]}."
        )

    sample_indices = df["sample_index"].to_numpy()

    if sample_indices.min() < 0 or sample_indices.max() >= X.shape[0]:
        raise IndexError(
            "Prediction sample_index values are outside X_raw.npy bounds."
        )

    feature_rows = []

    for start in range(
        0,
        len(df),
        SIGNAL_BATCH_SIZE,
    ):
        end = min(
            start + SIGNAL_BATCH_SIZE,
            len(df),
        )

        batch_df = df.iloc[start:end]
        indices = batch_df["sample_index"].to_numpy()

        batch = np.asarray(
            X[indices],
            dtype=np.float64,
        )

        if not np.isfinite(batch).all():
            raise ValueError(
                "NaN or Inf values found in selected raw sequences."
            )

        for local_index, (_, row) in enumerate(
            batch_df.iterrows()
        ):
            sequence = batch[local_index]

            channel_mean = sequence.mean(axis=0)
            channel_std = sequence.std(axis=0)
            channel_rms = np.sqrt(
                np.mean(np.square(sequence), axis=0)
            )
            channel_mean_abs = np.mean(
                np.abs(sequence),
                axis=0,
            )

            feature_row = {
                "sample_index": int(row["sample_index"]),
                "true_class": row["true_class"],
                "task": row["task"],
                "wrist": row["wrist"],
            }

            for channel_index, channel_name in enumerate(
                CHANNEL_NAMES
            ):
                feature_row[f"{channel_name}_mean"] = float(
                    channel_mean[channel_index]
                )

                feature_row[f"{channel_name}_std"] = float(
                    channel_std[channel_index]
                )

                feature_row[f"{channel_name}_rms"] = float(
                    channel_rms[channel_index]
                )

                feature_row[f"{channel_name}_mean_abs"] = float(
                    channel_mean_abs[channel_index]
                )

            feature_rows.append(feature_row)

        print(
            f"Processed signal windows: {end}/{len(df)}",
            end="\r",
        )

    print()

    features_df = pd.DataFrame(feature_rows)

    save_csv(
        features_df,
        "raw_signal_features_per_window.csv",
    )

    feature_columns = [
        column
        for column in features_df.columns
        if column not in [
            "sample_index",
            "true_class",
            "task",
            "wrist",
        ]
    ]

    class_signal_summary = (
        features_df.groupby("true_class")[feature_columns]
        .agg(["mean", "std", "median"])
    )

    class_signal_summary.columns = [
        f"{feature}_{statistic}"
        for feature, statistic in class_signal_summary.columns
    ]

    class_signal_summary = class_signal_summary.reset_index()

    save_csv(
        class_signal_summary,
        "raw_signal_summary_by_actual_class.csv",
    )

    print("\nRaw signal summary saved.")
    print(
        "Reminder: these are descriptive statistics, "
        "not proof of disease-specific signal differences."
    )


# ============================================================
# 6. TASK AND WRIST DISTRIBUTION
# ============================================================


def analyze_distributions(df):
    print("\n========== TASK AND WRIST DISTRIBUTIONS ==========")

    task_distribution = pd.crosstab(
        df["true_class"],
        df["task"],
    )

    wrist_distribution = pd.crosstab(
        df["true_class"],
        df["wrist"],
    )

    save_csv(
        task_distribution.reset_index(),
        "task_distribution_by_actual_class.csv",
    )

    save_csv(
        wrist_distribution.reset_index(),
        "wrist_distribution_by_actual_class.csv",
    )

    print("\nTask distribution:")
    print(task_distribution.to_string())

    print("\nWrist distribution:")
    print(wrist_distribution.to_string())


# ============================================================
# MAIN
# ============================================================


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("NEUROSCREEN - PADS CNN DIAGNOSTIC ANALYSIS")
    print("=" * 65)

    print(f"\nProject root: {PROJECT_ROOT}")
    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Raw dataset: {RAW_DATA_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")

    df = load_predictions()

    analyze_overall_performance(df)

    analyze_by_group(
        df,
        group_column="task",
        prefix="task",
    )

    analyze_by_group(
        df,
        group_column="wrist",
        prefix="wrist",
    )

    analyze_participants(df)

    analyze_probabilities(df)

    analyze_distributions(df)

    analyze_raw_signals(df)

    print("\n" + "=" * 65)
    print("DIAGNOSTIC ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"\nAll reports are saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()