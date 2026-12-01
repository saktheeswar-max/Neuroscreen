
"""
NeuroScreen - Task-Specific Frequency Feature Analysis

Purpose:
1. Load all PADS frequency-domain features.
2. Aggregate windows at participant-task level.
3. Compare six classes separately for each movement task.
4. Perform Kruskal-Wallis statistical tests.
5. Apply Benjamini-Hochberg FDR correction.
6. Rank potentially informative task-feature combinations.

This is exploratory feature analysis, not a diagnostic model.
"""

from pathlib import Path

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kruskal

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "ml_features"
    / "frequency_domain_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "diagnostics"
    / "task_specific_feature_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders",
]

MIN_PARTICIPANTS_PER_CLASS = 2
FDR_THRESHOLD = 0.05


# ============================================================
# 2. BENJAMINI-HOCHBERG FDR CORRECTION
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    m = len(sorted_p)

    ranks = np.arange(1, m + 1)

    sorted_adjusted = sorted_p * m / ranks

    sorted_adjusted = np.minimum.accumulate(
        sorted_adjusted[::-1]
    )[::-1]

    sorted_adjusted = np.clip(
        sorted_adjusted,
        0,
        1,
    )

    adjusted_valid = np.empty(m)

    adjusted_valid[order] = sorted_adjusted

    adjusted[valid_indices] = adjusted_valid

    return adjusted


# ============================================================
# 3. EFFECT SIZE
# ============================================================

def calculate_epsilon_squared(
    h_statistic,
    total_n,
    group_count,
):

    denominator = total_n - group_count

    if denominator <= 0:
        return np.nan

    value = (
        h_statistic - group_count + 1
    ) / denominator

    return float(max(0, value))


# ============================================================
# 4. LOAD DATASET
# ============================================================

def load_data():

    print("\nLoading frequency-domain dataset...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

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

    if not feature_columns:

        raise ValueError(
            "No frequency feature columns found."
        )

    if df["sample_index"].duplicated().any():

        raise ValueError(
            "Duplicate sample_index values detected."
        )

    if df[metadata_columns].isnull().any().any():

        raise ValueError(
            "Missing metadata values detected."
        )

    if df[feature_columns].isnull().any().any():

        raise ValueError(
            "Missing feature values detected."
        )

    feature_array = df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(feature_array).all():

        raise ValueError(
            "Infinite or non-finite feature values detected."
        )

    unexpected_classes = (
        set(df["true_class"].unique())
        - set(CLASS_NAMES)
    )

    if unexpected_classes:

        raise ValueError(
            f"Unexpected class names: {unexpected_classes}"
        )

    print("\nDATASET INFORMATION")
    print("-" * 60)

    print(f"Total windows       : {len(df):,}")
    print(f"Participants        : {df['patient_id'].nunique()}")
    print(f"Movement tasks      : {df['task'].nunique()}")
    print(f"Classes             : {df['true_class'].nunique()}")
    print(f"Frequency features  : {len(feature_columns)}")

    print("\nTasks found:")

    for task in sorted(df["task"].unique()):

        print(f"  - {task}")

    return df, feature_columns


# ============================================================
# 5. PARTICIPANT-TASK AGGREGATION
# ============================================================

def aggregate_participant_task_features(
    df,
    feature_columns,
):

    print("\nAggregating windows by participant and task...")

    grouping_columns = [
        "patient_id",
        "true_class",
        "label",
        "task",
    ]

    # Median across windows and both wrists.
    # Each participant contributes one row per task.

    aggregated = (
        df.groupby(
            grouping_columns,
            observed=True,
        )[feature_columns]
        .median()
        .reset_index()
    )

    print(
        f"Participant-task observations: "
        f"{len(aggregated):,}"
    )

    print(
        f"Unique participants: "
        f"{aggregated['patient_id'].nunique()}"
    )

    return aggregated


# ============================================================
# 6. PARTICIPANT COUNTS PER TASK AND CLASS
# ============================================================

def create_participant_count_table(aggregated):

    counts = (
        aggregated.groupby(
            ["task", "true_class"],
            observed=True,
        )["patient_id"]
        .nunique()
        .reset_index(name="participants")
    )

    pivot = counts.pivot(
        index="task",
        columns="true_class",
        values="participants",
    )

    pivot = pivot.reindex(
        columns=CLASS_NAMES
    )

    pivot = pivot.fillna(0).astype(int)

    output_file = (
        OUTPUT_DIR
        / "participants_per_task_and_class.csv"
    )

    pivot.to_csv(output_file)

    return pivot


# ============================================================
# 7. CLASS-WISE DESCRIPTIVE STATISTICS
# ============================================================

def calculate_class_feature_statistics(
    aggregated,
    feature_columns,
):

    print("\nCalculating class-wise feature statistics...")

    rows = []

    tasks = sorted(
        aggregated["task"].unique()
    )

    for task in tasks:

        task_df = aggregated[
            aggregated["task"] == task
        ]

        for class_name in CLASS_NAMES:

            class_df = task_df[
                task_df["true_class"] == class_name
            ]

            if class_df.empty:
                continue

            for feature in feature_columns:

                values = class_df[
                    feature
                ].to_numpy(dtype=float)

                rows.append({

                    "task": task,

                    "class": class_name,

                    "feature": feature,

                    "participants": len(values),

                    "mean": np.mean(values),

                    "median": np.median(values),

                    "std": (
                        np.std(values, ddof=1)
                        if len(values) > 1
                        else np.nan
                    ),

                    "q25": np.percentile(values, 25),

                    "q75": np.percentile(values, 75),

                })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR
        / "class_feature_statistics_by_task.csv",
        index=False,
    )

    return result


# ============================================================
# 8. TASK-SPECIFIC KRUSKAL-WALLIS TESTS
# ============================================================

def run_task_specific_tests(
    aggregated,
    feature_columns,
):

    print("\nRunning task-specific statistical tests...")

    rows = []

    tasks = sorted(
        aggregated["task"].unique()
    )

    total_tasks = len(tasks)

    for task_number, task in enumerate(tasks, start=1):

        print(
            f"\n[{task_number}/{total_tasks}] "
            f"Analyzing task: {task}"
        )

        task_df = aggregated[
            aggregated["task"] == task
        ]

        for feature in feature_columns:

            groups = []

            group_names = []

            for class_name in CLASS_NAMES:

                values = task_df.loc[
                    task_df["true_class"] == class_name,
                    feature,
                ].dropna().to_numpy()

                if (
                    len(values)
                    >= MIN_PARTICIPANTS_PER_CLASS
                ):

                    groups.append(values)

                    group_names.append(class_name)

            if len(groups) < 2:
                continue

            try:

                statistic, p_value = kruskal(
                    *groups
                )

                total_n = sum(
                    len(group)
                    for group in groups
                )

                effect_size = calculate_epsilon_squared(
                    statistic,
                    total_n,
                    len(groups),
                )

                rows.append({

                    "task": task,

                    "feature": feature,

                    "kruskal_h": statistic,

                    "p_value": p_value,

                    "epsilon_squared": effect_size,

                    "participants_tested": total_n,

                    "classes_tested": len(groups),

                    "classes_in_test": "; ".join(
                        group_names
                    ),

                })

            except ValueError:

                continue

    results = pd.DataFrame(rows)

    if results.empty:

        raise RuntimeError(
            "No valid statistical tests completed."
        )

    # Apply FDR correction across all task-feature tests.

    results["fdr_q_value"] = benjamini_hochberg(
        results["p_value"].to_numpy()
    )

    results["significant_fdr_0_05"] = (
        results["fdr_q_value"] < FDR_THRESHOLD
    )

    results = results.sort_values(
        [
            "fdr_q_value",
            "epsilon_squared",
        ],
        ascending=[
            True,
            False,
        ],
    )

    results.to_csv(
        OUTPUT_DIR
        / "task_feature_statistical_tests.csv",
        index=False,
    )

    return results


# ============================================================
# 9. TASK DISCRIMINATIVE SUMMARY
# ============================================================

def create_task_summary(test_results):

    summary = (
        test_results.groupby("task")
        .agg(

            tested_features=(
                "feature",
                "count",
            ),

            significant_features=(
                "significant_fdr_0_05",
                "sum",
            ),

            minimum_q_value=(
                "fdr_q_value",
                "min",
            ),

            median_epsilon_squared=(
                "epsilon_squared",
                "median",
            ),

            maximum_epsilon_squared=(
                "epsilon_squared",
                "max",
            ),

        )
        .reset_index()
    )

    summary = summary.sort_values(
        [
            "significant_features",
            "maximum_epsilon_squared",
        ],
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR
        / "task_discriminative_summary.csv",
        index=False,
    )

    return summary


# ============================================================
# 10. TOP TEN FEATURES PER TASK
# ============================================================

def create_top_feature_report(test_results):

    top_features = (
        test_results.sort_values(
            [
                "fdr_q_value",
                "epsilon_squared",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .groupby(
            "task",
            observed=True,
        )
        .head(10)
        .reset_index(drop=True)
    )

    top_features.to_csv(
        OUTPUT_DIR
        / "top_10_features_per_task.csv",
        index=False,
    )

    return top_features


# ============================================================
# 11. SAVE ANALYSIS SUMMARY
# ============================================================

def save_analysis_summary(
    df,
    aggregated,
    feature_columns,
    test_results,
    task_summary,
):

    summary = {

        "project": "NeuroScreen",

        "dataset": "PADS",

        "analysis": "Task-specific frequency feature analysis",

        "original_windows": int(len(df)),

        "unique_participants": int(
            df["patient_id"].nunique()
        ),

        "movement_tasks": sorted(
            df["task"].unique().tolist()
        ),

        "classes": CLASS_NAMES,

        "frequency_feature_count": len(
            feature_columns
        ),

        "participant_task_observations": int(
            len(aggregated)
        ),

        "total_statistical_tests": int(
            len(test_results)
        ),

        "fdr_significant_tests": int(
            test_results[
                "significant_fdr_0_05"
            ].sum()
        ),

        "top_task_by_significant_feature_count": (
            str(task_summary.iloc[0]["task"])
            if len(task_summary) > 0
            else None
        ),

        "fdr_threshold": FDR_THRESHOLD,

        "aggregation": (
            "Median across windows and both wrists "
            "for each participant and task"
        ),

        "interpretation": (
            "Exploratory statistical associations; "
            "not diagnostic performance."
        ),

    }

    with open(
        OUTPUT_DIR / "analysis_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "NEUROSCREEN TASK-SPECIFIC "
        "FREQUENCY FEATURE ANALYSIS"
    )

    print("=" * 70)

    df, feature_columns = load_data()

    aggregated = aggregate_participant_task_features(
        df,
        feature_columns,
    )

    aggregated.to_csv(
        OUTPUT_DIR
        / "participant_task_features.csv",
        index=False,
    )

    participant_counts = create_participant_count_table(
        aggregated
    )

    calculate_class_feature_statistics(
        aggregated,
        feature_columns,
    )

    test_results = run_task_specific_tests(
        aggregated,
        feature_columns,
    )

    task_summary = create_task_summary(
        test_results
    )

    top_features = create_top_feature_report(
        test_results
    )

    save_analysis_summary(
        df,
        aggregated,
        feature_columns,
        test_results,
        task_summary,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PARTICIPANTS PER TASK AND CLASS")
    print("=" * 70)

    print(
        participant_counts.to_string()
    )

    print("\n" + "=" * 70)
    print("TASK DISCRIMINATIVE SUMMARY")
    print("=" * 70)

    print(
        task_summary.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("TOP FEATURES PER TASK")
    print("=" * 70)

    display_columns = [
        "task",
        "feature",
        "kruskal_h",
        "p_value",
        "fdr_q_value",
        "epsilon_squared",
    ]

    print(
        top_features[
            display_columns
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(
        f"Total statistical tests: {len(test_results)}"
    )

    print(
        "FDR-significant tests: "
        f"{test_results['significant_fdr_0_05'].sum()}"
    )

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print(
        "\nNOTE: Statistical associations do not establish "
        "diagnostic accuracy."
    )


if __name__ == "__main__":
    main()
