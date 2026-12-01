
"""
NEUROSCREEN
PADS PARTICIPANT-LEVEL AND TASK-CONTROLLED FEATURE ANALYSIS

Purpose:
1. Match test-window signal features with PADS participant metadata.
2. Aggregate overlapping windows at participant level.
3. Compare participants performing the same movement task.
4. Compare left and right wrist features.
5. Calculate descriptive feature statistics by condition.
6. Run exploratory Kruskal-Wallis tests across conditions.
7. Apply Benjamini-Hochberg FDR correction to exploratory tests.

This script:
- Does NOT train a model.
- Does NOT modify the dataset.
- Does NOT modify existing model checkpoints.
- Uses only the existing test-window feature CSV and metadata.

Important:
These are exploratory research analyses, not clinical diagnostic tests.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.stats import kruskal


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "diagnostics"
    / "unweighted_experiment"
    / "raw_signal_features_per_window.csv"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "sequence_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "diagnostics"
    / "participant_feature_analysis"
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

STATISTICS = [
    "mean",
    "std",
    "rms",
    "mean_abs",
]

FEATURE_COLUMNS = [
    f"{channel}_{stat}"
    for channel in CHANNEL_NAMES
    for stat in STATISTICS
]

EXPECTED_CLASSES = set(CLASS_NAMES)


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"[SAVED] {path}")


def save_json(data, filename):
    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)

    print(f"[SAVED] {path}")


def validate_file(path, description):
    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def bh_fdr(p_values):
    """
    Benjamini-Hochberg false discovery rate correction.

    Returns adjusted p-values in the original order.
    NaN values remain NaN.
    """

    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    m = len(sorted_p)

    adjusted_sorted = (
        sorted_p * m / np.arange(1, m + 1)
    )

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0.0,
        1.0,
    )

    original_order = np.empty(m)
    original_order[order] = adjusted_sorted

    adjusted[valid_indices] = original_order

    return adjusted


# ============================================================
# 3. LOAD FEATURE DATA
# ============================================================

def load_feature_data():

    validate_file(
        FEATURES_PATH,
        "Raw signal feature file",
    )

    df = pd.read_csv(FEATURES_PATH)

    required_columns = [
        "sample_index",
        "true_class",
        "task",
        "wrist",
    ] + FEATURE_COLUMNS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in feature file: {missing}"
        )

    if df["sample_index"].duplicated().any():
        raise ValueError(
            "Duplicate sample_index values in feature data."
        )

    df["sample_index"] = pd.to_numeric(
        df["sample_index"],
        errors="raise",
    ).astype(int)

    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    if not np.isfinite(
        df[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "NaN or infinite feature values detected."
        )

    unknown_classes = (
        set(df["true_class"].dropna().unique())
        - EXPECTED_CLASSES
    )

    if unknown_classes:
        raise ValueError(
            f"Unexpected classes: {unknown_classes}"
        )

    print(f"Feature windows: {len(df)}")
    print(
        f"Unique sample indices: "
        f"{df['sample_index'].nunique()}"
    )

    return df


# ============================================================
# 4. LOAD PADS METADATA
# ============================================================

def load_metadata():

    validate_file(
        METADATA_PATH,
        "PADS metadata file",
    )

    metadata = pd.read_csv(METADATA_PATH)

    required_columns = [
        "sample_index",
        "patient_id",
        "condition",
        "label",
        "task",
        "wrist",
    ]

    missing = [
        col for col in required_columns
        if col not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    if metadata["sample_index"].duplicated().any():
        raise ValueError(
            "Duplicate sample_index values in metadata."
        )

    metadata["sample_index"] = pd.to_numeric(
        metadata["sample_index"],
        errors="raise",
    ).astype(int)

    metadata["patient_id"] = metadata[
        "patient_id"
    ].astype(str)

    print(f"Metadata records: {len(metadata)}")
    print(
        f"Unique metadata participants: "
        f"{metadata['patient_id'].nunique()}"
    )

    return metadata


# ============================================================
# 5. MATCH FEATURES WITH METADATA
# ============================================================

def match_metadata_and_features(features, metadata):

    print_section("MATCHING FEATURES WITH METADATA")

    merged = features.merge(
        metadata[
            [
                "sample_index",
                "patient_id",
                "condition",
                "label",
                "task",
                "wrist",
            ]
        ],
        on="sample_index",
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("_feature", "_metadata"),
    )

    unmatched = int(
        (merged["_merge"] != "both").sum()
    )

    if unmatched > 0:
        raise ValueError(
            f"{unmatched} feature windows could not be matched "
            "to metadata."
        )

    checks = {
        "condition_mismatches": int(
            (
                merged["true_class"]
                != merged["condition"]
            ).sum()
        ),
        "task_mismatches": int(
            (
                merged["task_feature"]
                != merged["task_metadata"]
            ).sum()
        ),
        "wrist_mismatches": int(
            (
                merged["wrist_feature"]
                != merged["wrist_metadata"]
            ).sum()
        ),
    }

    if any(checks.values()):
        raise ValueError(
            f"Metadata mismatch detected: {checks}"
        )

    merged["task"] = merged["task_metadata"]
    merged["wrist"] = merged["wrist_metadata"]
    merged["true_class"] = merged["condition"]

    merged = merged.drop(
        columns=[
            "_merge",
            "task_feature",
            "task_metadata",
            "wrist_feature",
            "wrist_metadata",
            "condition",
        ]
    )

    merged["patient_id"] = merged[
        "patient_id"
    ].astype(str)

    print(f"Matched windows: {len(merged)}")
    print(
        f"Unique participants: "
        f"{merged['patient_id'].nunique()}"
    )

    print("Metadata validation:")
    print(json.dumps(checks, indent=4))

    save_json(
        {
            "matched_windows": len(merged),
            "unique_participants": int(
                merged["patient_id"].nunique()
            ),
            "unmatched_windows": unmatched,
            **checks,
        },
        "metadata_matching_validation.json",
    )

    return merged


# ============================================================
# 6. PARTICIPANT + TASK FEATURE AGGREGATION
# ============================================================

def aggregate_participant_task(df):

    print_section(
        "PARTICIPANT-LEVEL TASK AGGREGATION"
    )

    """
    Each participant contributes one median feature value
    per task, using both wrists and all available windows.

    This prevents overlapping windows from being treated
    as independent participants.

    Each participant is one observation within each task.
    """

    grouping = [
        "patient_id",
        "true_class",
        "label",
        "task",
    ]

    participant_task = (
        df.groupby(
            grouping,
            dropna=False,
        )[FEATURE_COLUMNS]
        .median()
        .reset_index()
    )

    save_csv(
        participant_task,
        "participant_task_features.csv",
    )

    print(
        f"Participant-task observations: "
        f"{len(participant_task)}"
    )

    print(
        f"Unique participants: "
        f"{participant_task['patient_id'].nunique()}"
    )

    return participant_task


# ============================================================
# 7. PARTICIPANT + TASK + WRIST AGGREGATION
# ============================================================

def aggregate_participant_task_wrist(df):

    print_section(
        "PARTICIPANT-TASK-WRIST AGGREGATION"
    )

    grouping = [
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    participant_task_wrist = (
        df.groupby(
            grouping,
            dropna=False,
        )[FEATURE_COLUMNS]
        .median()
        .reset_index()
    )

    save_csv(
        participant_task_wrist,
        "participant_task_wrist_features.csv",
    )

    print(
        f"Participant-task-wrist observations: "
        f"{len(participant_task_wrist)}"
    )

    return participant_task_wrist


# ============================================================
# 8. PARTICIPANT-LEVEL OVERALL AGGREGATION
# ============================================================

def aggregate_participant_overall(df):

    print_section(
        "OVERALL PARTICIPANT AGGREGATION"
    )

    grouping = [
        "patient_id",
        "true_class",
        "label",
    ]

    participant_overall = (
        df.groupby(
            grouping,
            dropna=False,
        )[FEATURE_COLUMNS]
        .median()
        .reset_index()
    )

    save_csv(
        participant_overall,
        "participant_overall_features.csv",
    )

    participant_counts = (
        participant_overall
        .groupby("true_class")
        .agg(
            participants=("patient_id", "nunique")
        )
        .reset_index()
    )

    save_csv(
        participant_counts,
        "participant_counts_by_condition.csv",
    )

    print(
        participant_counts.to_string(index=False)
    )

    return participant_overall


# ============================================================
# 9. TASK-CONTROLLED CLASS FEATURE SUMMARY
# ============================================================

def analyze_task_class_features(participant_task):

    print_section(
        "TASK-CONTROLLED FEATURE SUMMARIES"
    )

    rows = []

    for (task, condition), group in participant_task.groupby(
        ["task", "true_class"]
    ):

        row = {
            "task": task,
            "condition": condition,
            "participants": int(
                group["patient_id"].nunique()
            ),
        }

        for feature in FEATURE_COLUMNS:

            values = group[feature].dropna()

            if len(values) == 0:
                continue

            row[f"{feature}_median"] = float(
                values.median()
            )

            row[f"{feature}_q25"] = float(
                values.quantile(0.25)
            )

            row[f"{feature}_q75"] = float(
                values.quantile(0.75)
            )

            row[f"{feature}_mean"] = float(
                values.mean()
            )

            row[f"{feature}_std"] = float(
                values.std()
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    save_csv(
        summary,
        "task_controlled_class_feature_summary.csv",
    )

    print(
        f"Task-condition groups: {len(summary)}"
    )


# ============================================================
# 10. EXPLORATORY KRUSKAL-WALLIS TESTS
# ============================================================

def analyze_task_feature_statistics(participant_task):

    print_section(
        "EXPLORATORY TASK-CONTROLLED STATISTICAL TESTS"
    )

    """
    For each task and feature, compare participant-level
    measurements across the available conditions.

    Kruskal-Wallis is a non-parametric omnibus test.

    This does NOT establish clinical significance.
    Results are exploratory and class sample sizes differ.
    """

    results = []

    tasks = sorted(
        participant_task["task"].dropna().unique()
    )

    for task in tasks:

        task_df = participant_task[
            participant_task["task"] == task
        ]

        for feature in FEATURE_COLUMNS:

            groups = []
            group_names = []

            for condition in CLASS_NAMES:

                values = task_df.loc[
                    task_df["true_class"] == condition,
                    feature,
                ].dropna().to_numpy(dtype=float)

                if len(values) >= 2:
                    groups.append(values)
                    group_names.append(condition)

            if len(groups) < 2:
                continue

            try:
                statistic, p_value = kruskal(*groups)

                total_n = sum(
                    len(group) for group in groups
                )

                k = len(groups)

                # Approximate Kruskal-Wallis epsilon-squared.
                epsilon_squared = (
                    statistic - k + 1
                ) / (total_n - k)

                epsilon_squared = max(
                    0.0,
                    float(epsilon_squared),
                )

                results.append({
                    "task": task,
                    "feature": feature,
                    "groups_compared": k,
                    "participants_total": total_n,
                    "conditions_included": "; ".join(
                        group_names
                    ),
                    "kruskal_h": float(statistic),
                    "p_value": float(p_value),
                    "epsilon_squared": epsilon_squared,
                })

            except ValueError as error:
                warnings.warn(
                    f"Could not test {task} / {feature}: {error}"
                )

    results_df = pd.DataFrame(results)

    if not results_df.empty:

        results_df["fdr_adjusted_p_value"] = (
            results_df
            .groupby("task")["p_value"]
            .transform(
                lambda values: bh_fdr(values.to_numpy())
            )
        )

        results_df["fdr_below_0_05"] = (
            results_df["fdr_adjusted_p_value"] < 0.05
        )

        results_df = results_df.sort_values(
            ["task", "fdr_adjusted_p_value"],
            ascending=[True, True],
        )

    save_csv(
        results_df,
        "task_controlled_kruskal_tests.csv",
    )

    print(
        f"Statistical tests performed: {len(results_df)}"
    )

    if not results_df.empty:

        print("\nSmallest FDR-adjusted p-values:")

        print(
            results_df.sort_values(
                "fdr_adjusted_p_value"
            ).head(20).to_string(index=False)
        )


# ============================================================
# 11. WRIST-LEVEL FEATURE ANALYSIS
# ============================================================

def analyze_wrist_features(participant_task_wrist):

    print_section(
        "WRIST-LEVEL FEATURE SUMMARIES"
    )

    rows = []

    for (task, condition, wrist), group in (
        participant_task_wrist.groupby(
            ["task", "true_class", "wrist"]
        )
    ):

        row = {
            "task": task,
            "condition": condition,
            "wrist": wrist,
            "participants": int(
                group["patient_id"].nunique()
            ),
        }

        for feature in FEATURE_COLUMNS:

            values = group[feature].dropna()

            if len(values) == 0:
                continue

            row[f"{feature}_median"] = float(
                values.median()
            )

            row[f"{feature}_q25"] = float(
                values.quantile(0.25)
            )

            row[f"{feature}_q75"] = float(
                values.quantile(0.75)
            )

        rows.append(row)

    wrist_summary = pd.DataFrame(rows)

    save_csv(
        wrist_summary,
        "participant_wrist_feature_summary.csv",
    )

    print(
        f"Wrist-condition-task groups: "
        f"{len(wrist_summary)}"
    )


# ============================================================
# 12. PARTICIPANT FEATURE DISTRIBUTION
# ============================================================

def analyze_participant_distributions(participant_overall):

    print_section(
        "PARTICIPANT-LEVEL FEATURE DISTRIBUTIONS"
    )

    rows = []

    for condition, group in participant_overall.groupby(
        "true_class"
    ):

        for feature in FEATURE_COLUMNS:

            values = group[feature].dropna()

            if len(values) == 0:
                continue

            rows.append({
                "condition": condition,
                "feature": feature,
                "participants": int(len(values)),
                "median": float(values.median()),
                "q25": float(values.quantile(0.25)),
                "q75": float(values.quantile(0.75)),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
            })

    distribution_df = pd.DataFrame(rows)

    save_csv(
        distribution_df,
        "participant_feature_distributions.csv",
    )


# ============================================================
# 13. DATASET AND PARTICIPANT VALIDATION
# ============================================================

def validate_participant_data(
    merged,
    participant_task,
    participant_task_wrist,
    participant_overall,
):

    print_section(
        "FINAL PARTICIPANT DATA VALIDATION"
    )

    validation = {
        "test_windows": int(len(merged)),
        "unique_test_participants": int(
            merged["patient_id"].nunique()
        ),
        "unique_tasks": int(
            merged["task"].nunique()
        ),
        "unique_wrists": int(
            merged["wrist"].nunique()
        ),
        "unique_conditions": int(
            merged["true_class"].nunique()
        ),
        "participant_task_observations": int(
            len(participant_task)
        ),
        "participant_task_wrist_observations": int(
            len(participant_task_wrist)
        ),
        "participant_overall_observations": int(
            len(participant_overall)
        ),
    }

    save_json(
        validation,
        "participant_analysis_validation.json",
    )

    print(json.dumps(validation, indent=4))


# ============================================================
# 14. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("NEUROSCREEN - PARTICIPANT FEATURE ANALYSIS")
    print("=" * 70)

    print(f"\nProject root:\n{PROJECT_ROOT}")
    print(f"\nFeatures:\n{FEATURES_PATH}")
    print(f"\nMetadata:\n{METADATA_PATH}")
    print(f"\nOutput:\n{OUTPUT_DIR}")

    # Load data
    features = load_feature_data()
    metadata = load_metadata()

    # Match participant metadata
    merged = match_metadata_and_features(
        features,
        metadata,
    )

    # Aggregate windows to participant/task level
    participant_task = aggregate_participant_task(
        merged
    )

    # Aggregate windows to participant/task/wrist level
    participant_task_wrist = (
        aggregate_participant_task_wrist(merged)
    )

    # Aggregate all test windows per participant
    participant_overall = aggregate_participant_overall(
        merged
    )

    # Task-controlled summaries
    analyze_task_class_features(
        participant_task
    )

    # Exploratory statistical comparisons
    analyze_task_feature_statistics(
        participant_task
    )

    # Wrist summaries
    analyze_wrist_features(
        participant_task_wrist
    )

    # Participant distributions
    analyze_participant_distributions(
        participant_overall
    )

    # Validation summary
    validate_participant_data(
        merged,
        participant_task,
        participant_task_wrist,
        participant_overall,
    )

    print("\n" + "=" * 70)
    print("PARTICIPANT FEATURE ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"\nReports saved in:\n{OUTPUT_DIR}")

    print(
        "\nIMPORTANT: Statistical differences do not establish "
        "clinical diagnostic ability."
    )


if __name__ == "__main__":
    main()
