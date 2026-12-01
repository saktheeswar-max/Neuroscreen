
"""
===============================================================
NEUROSCREEN
PADS FREQUENCY-DOMAIN FEATURE ANALYSIS
===============================================================

Purpose:
1. Load the original PADS raw IMU sequences.
2. Select exactly the Fold 1 test windows.
3. Match each window with participant metadata.
4. Extract frequency-domain features from six IMU channels.
5. Calculate power spectral density using Welch's method.
6. Calculate dominant frequency and spectral centroid.
7. Calculate spectral entropy and spectral bandwidth.
8. Calculate absolute and relative frequency-band power.
9. Aggregate features at participant, task and wrist levels.
10. Generate descriptive condition-level reports.

Dataset:
- Sampling rate: 100 Hz
- Window length: 512 samples
- Channels: 6
- Accelerometer: X, Y, Z
- Gyroscope: X, Y, Z

IMPORTANT:
- This script does not train a model.
- This script does not modify the original dataset.
- This script does not modify model checkpoints.
- Only Fold 1 test windows are analyzed.
- Frequency features are exploratory research features.
- Frequency bands are descriptive, not diagnostic thresholds.
===============================================================
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.signal import welch, detrend


# ===============================================================
# 1. CONFIGURATION
# ===============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Original PADS sequences
RAW_DATA_PATH = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "X_raw.npy"
)

# PADS metadata
METADATA_PATH = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "sequence_metadata.csv"
)

# Existing Fold 1 test predictions
PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "multiclass"
    / "unweighted_experiment"
    / "unweighted_fold_1_test_predictions.csv"
)

# New output directory
OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "diagnostics"
    / "frequency_analysis"
)

# Sensor configuration
SAMPLING_RATE = 100.0
WINDOW_LENGTH = 512

CHANNEL_NAMES = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

CLASS_NAMES = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders",
]

# Frequency analysis range.
# Frequencies below 0.5 Hz are excluded from the
# dominant-frequency and entropy calculations.
MIN_ANALYSIS_FREQUENCY = 0.5
MAX_ANALYSIS_FREQUENCY = 45.0

# Welch PSD settings.
# nperseg=256 gives approximately 0.39 Hz frequency spacing.
WELCH_SEGMENT_LENGTH = 256
WELCH_OVERLAP = 128

# Process a limited number of windows at once.
BATCH_SIZE = 128

# Descriptive frequency bands.
# These are exploratory analysis bands, not clinical boundaries.
FREQUENCY_BANDS = {
    "very_low": (0.5, 3.0),
    "low": (3.0, 8.0),
    "mid": (8.0, 12.0),
    "high": (12.0, 30.0),
    "very_high": (30.0, 45.0),
}

# Probability of a signal window being rejected if non-finite.
# Invalid signals are treated as errors rather than silently dropped.


# ===============================================================
# 2. OUTPUT HELPERS
# ===============================================================

def print_section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_csv(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(path, index=False)

    print(f"[SAVED] {path}")


def save_json(data, filename):

    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )

    print(f"[SAVED] {path}")


def validate_file(path, description):

    if not path.exists():

        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


# ===============================================================
# 3. LOAD PREDICTION INDICES
# ===============================================================

def load_test_indices():

    print_section("LOADING FOLD 1 TEST INDICES")

    validate_file(
        PREDICTIONS_PATH,
        "Fold 1 test predictions",
    )

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    if "sample_index" not in predictions.columns:

        raise ValueError(
            "sample_index is missing from the prediction file."
        )

    predictions["sample_index"] = pd.to_numeric(
        predictions["sample_index"],
        errors="raise",
    ).astype(int)

    if predictions["sample_index"].duplicated().any():

        raise ValueError(
            "Duplicate sample_index values in predictions."
        )

    indices = predictions[
        "sample_index"
    ].to_numpy(dtype=np.int64)

    if len(indices) == 0:

        raise ValueError(
            "No test sample indices found."
        )

    print(f"Test windows: {len(indices)}")
    print(
        f"Unique test indices: {len(np.unique(indices))}"
    )

    return indices


# ===============================================================
# 4. LOAD AND VALIDATE METADATA
# ===============================================================

def load_metadata(test_indices):

    print_section("LOADING PADS METADATA")

    validate_file(
        METADATA_PATH,
        "PADS metadata",
    )

    metadata = pd.read_csv(
        METADATA_PATH
    )

    required_columns = [
        "sample_index",
        "patient_id",
        "condition",
        "label",
        "task",
        "wrist",
    ]

    missing = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing:

        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    metadata["sample_index"] = pd.to_numeric(
        metadata["sample_index"],
        errors="raise",
    ).astype(int)

    if metadata["sample_index"].duplicated().any():

        raise ValueError(
            "Duplicate sample indices found in metadata."
        )

    selected = metadata[
        metadata["sample_index"].isin(test_indices)
    ].copy()

    if len(selected) != len(test_indices):

        missing_indices = set(test_indices) - set(
            selected["sample_index"]
        )

        raise ValueError(
            f"Metadata missing {len(missing_indices)} test indices."
        )

    selected["patient_id"] = (
        selected["patient_id"].astype(str)
    )

    print(f"Metadata records: {len(metadata)}")
    print(f"Selected test records: {len(selected)}")
    print(
        f"Test participants: "
        f"{selected['patient_id'].nunique()}"
    )

    return selected


# ===============================================================
# 5. VALIDATE RAW DATASET
# ===============================================================

def load_raw_dataset():

    print_section("LOADING RAW PADS SEQUENCES")

    validate_file(
        RAW_DATA_PATH,
        "PADS raw sequence dataset",
    )

    X = np.load(
        RAW_DATA_PATH,
        mmap_mode="r",
    )

    print(f"Dataset shape: {X.shape}")
    print(f"Dataset dtype: {X.dtype}")

    expected_shape = (
        WINDOW_LENGTH,
        len(CHANNEL_NAMES),
    )

    if X.ndim != 3:

        raise ValueError(
            "Expected X_raw.npy with three dimensions."
        )

    if X.shape[1:] != expected_shape:

        raise ValueError(
            f"Expected each sequence shape to be "
            f"{expected_shape}, got {X.shape[1:]}."
        )

    print(
        f"Sampling rate: {SAMPLING_RATE} Hz"
    )

    print(
        f"Window duration: "
        f"{WINDOW_LENGTH / SAMPLING_RATE:.2f} seconds"
    )

    print(
        f"Nyquist frequency: "
        f"{SAMPLING_RATE / 2:.1f} Hz"
    )

    return X


# ===============================================================
# 6. FREQUENCY FEATURE EXTRACTION
# ===============================================================

def calculate_spectral_entropy(psd):

    total_power = np.sum(psd)

    if total_power <= 0:

        return np.nan

    probabilities = psd / total_power

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    if len(probabilities) <= 1:

        return 0.0

    normalized_entropy = (
        entropy / np.log2(len(probabilities))
    )

    return float(normalized_entropy)


def extract_channel_frequency_features(signal):

    signal = np.asarray(
        signal,
        dtype=np.float64,
    )

    if not np.isfinite(signal).all():

        raise ValueError(
            "NaN or Inf detected in sensor signal."
        )

    # Remove linear trend and DC component.
    signal = detrend(
        signal,
        type="linear",
    )

    # Welch power spectral density.
    frequencies, psd = welch(
        signal,
        fs=SAMPLING_RATE,
        window="hann",
        nperseg=WELCH_SEGMENT_LENGTH,
        noverlap=WELCH_OVERLAP,
        detrend="constant",
        scaling="density",
        average="mean",
    )

    valid = (
        (frequencies >= MIN_ANALYSIS_FREQUENCY)
        & (frequencies <= MAX_ANALYSIS_FREQUENCY)
    )

    frequencies = frequencies[valid]
    psd = psd[valid]

    if len(frequencies) < 2:

        raise ValueError(
            "Insufficient frequency bins."
        )

    # Total analyzed spectral power.
    total_power = float(
        np.trapezoid(
            psd,
            frequencies,
        )
    )

    # Basic spectral descriptors.
    if total_power > 0:

        centroid = float(
            np.sum(frequencies * psd)
            / np.sum(psd)
        )

        bandwidth = float(
            np.sqrt(
                np.sum(
                    ((frequencies - centroid) ** 2)
                    * psd
                )
                / np.sum(psd)
            )
        )

        dominant_index = int(
            np.argmax(psd)
        )

        dominant_frequency = float(
            frequencies[dominant_index]
        )

        peak_psd = float(
            psd[dominant_index]
        )

        entropy = calculate_spectral_entropy(
            psd
        )

    else:

        centroid = np.nan
        bandwidth = np.nan
        dominant_frequency = np.nan
        peak_psd = np.nan
        entropy = np.nan

    features = {
        "total_spectral_power": total_power,
        "dominant_frequency": dominant_frequency,
        "peak_psd": peak_psd,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_entropy": entropy,
    }

    # Frequency-band absolute and relative power.
    for band_name, (low, high) in FREQUENCY_BANDS.items():

        band_mask = (
            (frequencies >= low)
            & (frequencies < high)
        )

        band_frequencies = frequencies[band_mask]
        band_psd = psd[band_mask]

        if len(band_frequencies) >= 2:

            band_power = float(
                np.trapezoid(
                    band_psd,
                    band_frequencies,
                )
            )

        else:

            band_power = 0.0

        if total_power > 0:

            relative_power = (
                band_power / total_power
            )

        else:

            relative_power = np.nan

        features[
            f"{band_name}_absolute_power"
        ] = band_power

        features[
            f"{band_name}_relative_power"
        ] = float(relative_power)

    return features


# ===============================================================
# 7. EXTRACT FEATURES FOR ALL TEST WINDOWS
# ===============================================================

def extract_dataset_features(X, metadata, test_indices):

    print_section(
        "EXTRACTING FREQUENCY FEATURES"
    )

    metadata = metadata.set_index(
        "sample_index"
    ).loc[test_indices].reset_index()

    feature_rows = []

    total_windows = len(test_indices)

    for start in range(
        0,
        total_windows,
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            total_windows,
        )

        batch_indices = test_indices[start:end]

        batch_sequences = np.asarray(
            X[batch_indices],
            dtype=np.float64,
        )

        if not np.isfinite(batch_sequences).all():

            raise ValueError(
                f"Non-finite values found in batch {start}:{end}."
            )

        for local_index, sample_index in enumerate(
            batch_indices
        ):

            sequence = batch_sequences[
                local_index
            ]

            row = metadata.iloc[
                start + local_index
            ]

            feature_row = {
                "sample_index": int(sample_index),
                "patient_id": str(row["patient_id"]),
                "true_class": str(row["condition"]),
                "label": int(row["label"]),
                "task": str(row["task"]),
                "wrist": str(row["wrist"]),
            }

            for channel_index, channel_name in enumerate(
                CHANNEL_NAMES
            ):

                signal = sequence[
                    :,
                    channel_index,
                ]

                channel_features = (
                    extract_channel_frequency_features(
                        signal
                    )
                )

                for feature_name, value in (
                    channel_features.items()
                ):

                    feature_row[
                        f"{channel_name}_{feature_name}"
                    ] = value

            feature_rows.append(
                feature_row
            )

        print(
            f"Processed {end}/{total_windows} windows",
            end="\r",
        )

    print()

    features_df = pd.DataFrame(
        feature_rows
    )

    if len(features_df) != len(test_indices):

        raise RuntimeError(
            "Unexpected number of extracted feature rows."
        )

    if features_df["sample_index"].duplicated().any():

        raise RuntimeError(
            "Duplicate feature sample indices detected."
        )

    return features_df


# ===============================================================
# 8. PARTICIPANT-TASK AGGREGATION
# ===============================================================

def aggregate_participant_task(features_df):

    print_section(
        "PARTICIPANT-TASK FEATURE AGGREGATION"
    )

    metadata_columns = [
        "sample_index",
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    feature_columns = [
        column
        for column in features_df.columns
        if column not in metadata_columns
    ]

    grouping = [
        "patient_id",
        "true_class",
        "label",
        "task",
    ]

    participant_task = (
        features_df
        .groupby(
            grouping,
            dropna=False,
        )[feature_columns]
        .median()
        .reset_index()
    )

    print(
        f"Participant-task observations: "
        f"{len(participant_task)}"
    )

    print(
        f"Unique participants: "
        f"{participant_task['patient_id'].nunique()}"
    )

    save_csv(
        participant_task,
        "participant_task_frequency_features.csv",
    )

    return participant_task


# ===============================================================
# 9. PARTICIPANT-TASK-WRIST AGGREGATION
# ===============================================================

def aggregate_participant_task_wrist(features_df):

    print_section(
        "PARTICIPANT-TASK-WRIST AGGREGATION"
    )

    metadata_columns = [
        "sample_index",
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    feature_columns = [
        column
        for column in features_df.columns
        if column not in metadata_columns
    ]

    grouping = [
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    participant_task_wrist = (
        features_df
        .groupby(
            grouping,
            dropna=False,
        )[feature_columns]
        .median()
        .reset_index()
    )

    save_csv(
        participant_task_wrist,
        "participant_task_wrist_frequency_features.csv",
    )

    print(
        f"Participant-task-wrist observations: "
        f"{len(participant_task_wrist)}"
    )

    return participant_task_wrist


# ===============================================================
# 10. PARTICIPANT OVERALL AGGREGATION
# ===============================================================

def aggregate_participant_overall(features_df):

    print_section(
        "OVERALL PARTICIPANT FREQUENCY FEATURES"
    )

    metadata_columns = [
        "sample_index",
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    feature_columns = [
        column
        for column in features_df.columns
        if column not in metadata_columns
    ]

    grouping = [
        "patient_id",
        "true_class",
        "label",
    ]

    participant_overall = (
        features_df
        .groupby(
            grouping,
            dropna=False,
        )[feature_columns]
        .median()
        .reset_index()
    )

    save_csv(
        participant_overall,
        "participant_overall_frequency_features.csv",
    )

    counts = (
        participant_overall
        .groupby("true_class")
        .agg(
            participants=("patient_id", "nunique")
        )
        .reset_index()
    )

    save_csv(
        counts,
        "frequency_participant_counts.csv",
    )

    return participant_overall


# ===============================================================
# 11. CONDITION-LEVEL FEATURE SUMMARY
# ===============================================================

def analyze_condition_features(participant_task):

    print_section(
        "TASK-CONTROLLED CONDITION SUMMARIES"
    )

    metadata_columns = [
        "patient_id",
        "true_class",
        "label",
        "task",
    ]

    feature_columns = [
        column
        for column in participant_task.columns
        if column not in metadata_columns
    ]

    rows = []

    for (task, condition), group in (
        participant_task.groupby(
            ["task", "true_class"]
        )
    ):

        row = {
            "task": task,
            "condition": condition,
            "participants": int(
                group["patient_id"].nunique()
            ),
        }

        for feature in feature_columns:

            values = group[
                feature
            ].dropna()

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

            row[f"{feature}_std"] = (
                float(values.std())
                if len(values) > 1
                else np.nan
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    save_csv(
        summary,
        "frequency_features_by_task_and_condition.csv",
    )

    print(
        f"Task-condition groups: {len(summary)}"
    )


# ===============================================================
# 12. FREQUENCY FEATURE QUALITY SUMMARY
# ===============================================================

def analyze_feature_quality(features_df):

    print_section(
        "FREQUENCY FEATURE QUALITY CHECK"
    )

    metadata_columns = [
        "sample_index",
        "patient_id",
        "true_class",
        "label",
        "task",
        "wrist",
    ]

    feature_columns = [
        column
        for column in features_df.columns
        if column not in metadata_columns
    ]

    rows = []

    for feature in feature_columns:

        values = pd.to_numeric(
            features_df[feature],
            errors="coerce",
        )

        rows.append({
            "feature": feature,
            "total_windows": len(values),
            "valid_values": int(values.notna().sum()),
            "missing_values": int(values.isna().sum()),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        })

    quality_df = pd.DataFrame(rows)

    save_csv(
        quality_df,
        "frequency_feature_quality.csv",
    )

    print(
        f"Features analyzed: {len(feature_columns)}"
    )

    print(
        f"Total feature values: "
        f"{len(features_df) * len(feature_columns)}"
    )


# ===============================================================
# 13. ANALYSIS SUMMARY
# ===============================================================

def save_analysis_summary(
    features_df,
    participant_task,
    participant_task_wrist,
    participant_overall,
):

    print_section(
        "FREQUENCY ANALYSIS VALIDATION"
    )

    summary = {
        "analysis": "PADS frequency-domain analysis",
        "sampling_rate_hz": SAMPLING_RATE,
        "window_samples": WINDOW_LENGTH,
        "window_duration_seconds": (
            WINDOW_LENGTH / SAMPLING_RATE
        ),
        "nyquist_frequency_hz": (
            SAMPLING_RATE / 2
        ),
        "welch_segment_length": (
            WELCH_SEGMENT_LENGTH
        ),
        "welch_overlap": WELCH_OVERLAP,
        "frequency_resolution_hz": (
            SAMPLING_RATE / WELCH_SEGMENT_LENGTH
        ),
        "test_windows": int(len(features_df)),
        "unique_test_participants": int(
            features_df["patient_id"].nunique()
        ),
        "unique_tasks": int(
            features_df["task"].nunique()
        ),
        "unique_wrists": int(
            features_df["wrist"].nunique()
        ),
        "unique_conditions": int(
            features_df["true_class"].nunique()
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
        "channels": CHANNEL_NAMES,
        "frequency_bands_hz": FREQUENCY_BANDS,
        "method": "Welch power spectral density",
    }

    save_json(
        summary,
        "frequency_analysis_summary.json",
    )

    print(
        json.dumps(
            summary,
            indent=4,
        )
    )


# ===============================================================
# 14. MAIN
# ===============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("NEUROSCREEN - PADS FREQUENCY-DOMAIN ANALYSIS")
    print("=" * 70)

    print(f"\nProject root:\n{PROJECT_ROOT}")
    print(f"\nRaw data:\n{RAW_DATA_PATH}")
    print(f"\nMetadata:\n{METADATA_PATH}")
    print(f"\nTest predictions:\n{PREDICTIONS_PATH}")
    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    # Step 1: Load Fold 1 test indices.
    test_indices = load_test_indices()

    # Step 2: Load matching metadata.
    metadata = load_metadata(
        test_indices
    )

    # Step 3: Load original raw sensor sequences.
    X = load_raw_dataset()

    # Step 4: Validate test indices.
    if (
        test_indices.min() < 0
        or test_indices.max() >= X.shape[0]
    ):

        raise IndexError(
            "Test indices exceed the raw dataset boundaries."
        )

    # Step 5: Extract six-channel frequency features.
    features_df = extract_dataset_features(
        X,
        metadata,
        test_indices,
    )

    save_csv(
        features_df,
        "frequency_features_per_window.csv",
    )

    # Step 6: Participant/task aggregation.
    participant_task = aggregate_participant_task(
        features_df
    )

    # Step 7: Participant/task/wrist aggregation.
    participant_task_wrist = (
        aggregate_participant_task_wrist(
            features_df
        )
    )

    # Step 8: Overall participant aggregation.
    participant_overall = (
        aggregate_participant_overall(
            features_df
        )
    )

    # Step 9: Condition-level summaries.
    analyze_condition_features(
        participant_task
    )

    # Step 10: Feature quality checks.
    analyze_feature_quality(
        features_df
    )

    # Step 11: Save analysis summary.
    save_analysis_summary(
        features_df,
        participant_task,
        participant_task_wrist,
        participant_overall,
    )

    print_section(
        "FREQUENCY-DOMAIN ANALYSIS COMPLETED"
    )

    print(
        f"\nAll reports saved in:\n{OUTPUT_DIR}"
    )

    print(
        "\nRemember: frequency-domain differences are "
        "exploratory findings, not diagnostic evidence."
    )


if __name__ == "__main__":
    main()
