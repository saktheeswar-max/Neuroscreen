
"""
NeuroScreen - PADS Full Dataset Feature Engineering

Generates:
1. Time-domain features: 24 features per window
2. Frequency-domain features: 96 features per window
3. Combined features: 120 features per window

Processes all 42,210 windows.
Preserves participant-level five-fold assignments.
Does not modify original dataset files.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend, welch


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads"

RAW_DATA_PATH = DATA_DIR / "X_raw.npy"
METADATA_PATH = DATA_DIR / "sequence_metadata.csv"
FOLD_PATH = DATA_DIR / "patient_fold_assignments.csv"

OUTPUT_DIR = DATA_DIR / "ml_features"

CHANNEL_NAMES = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

SAMPLING_RATE = 100
WINDOW_LENGTH = 512

WELCH_SEGMENT_LENGTH = 256
WELCH_OVERLAP = 128

MIN_ANALYSIS_FREQUENCY = 0.5
MAX_ANALYSIS_FREQUENCY = 45.0

BATCH_SIZE = 128

FREQUENCY_BANDS = {
    "very_low": (0.5, 3.0),
    "low": (3.0, 8.0),
    "mid": (8.0, 12.0),
    "high": (12.0, 30.0),
    "very_high": (30.0, 45.0),
}

METADATA_COLUMNS = [
    "sample_index",
    "patient_id",
    "true_class",
    "label",
    "task",
    "wrist",
]


# ============================================================
# 2. UTILITIES
# ============================================================

def print_section(message):
    print("\n" + "=" * 70)
    print(message)
    print("=" * 70)


def validate_file(path, description):
    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


# ============================================================
# 3. LOAD AND VALIDATE ORIGINAL DATA
# ============================================================

def load_data():

    print_section("LOADING ORIGINAL PADS DATA")

    validate_file(RAW_DATA_PATH, "Raw sensor dataset")
    validate_file(METADATA_PATH, "Sequence metadata")
    validate_file(FOLD_PATH, "Patient fold assignments")

    X = np.load(
        RAW_DATA_PATH,
        mmap_mode="r",
    )

    metadata = pd.read_csv(METADATA_PATH)
    folds = pd.read_csv(FOLD_PATH)

    print("Raw data shape:", X.shape)
    print("Raw data dtype:", X.dtype)
    print("Metadata shape:", metadata.shape)
    print("Fold assignments shape:", folds.shape)

    expected_shape = (
        WINDOW_LENGTH,
        len(CHANNEL_NAMES),
    )

    if X.ndim != 3 or X.shape[1:] != expected_shape:
        raise ValueError(
            f"Unexpected raw data shape: {X.shape}"
        )

    required_metadata = [
        "sample_index",
        "patient_id",
        "condition",
        "label",
        "task",
        "wrist",
    ]

    missing = set(required_metadata) - set(metadata.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    if metadata["sample_index"].duplicated().any():
        raise ValueError("Duplicate metadata sample_index values.")

    metadata["sample_index"] = pd.to_numeric(
        metadata["sample_index"],
        errors="raise",
    ).astype(int)

    metadata["label"] = pd.to_numeric(
        metadata["label"],
        errors="raise",
    ).astype(int)

    metadata["patient_id"] = metadata["patient_id"].astype(str)

    # The existing pipeline uses sample_index as the row
    # position in X_raw.npy. Verify that mapping explicitly.
    expected_indices = np.arange(len(X), dtype=np.int64)

    actual_indices = np.sort(
        metadata["sample_index"].to_numpy(dtype=np.int64)
    )

    if not np.array_equal(actual_indices, expected_indices):
        raise ValueError(
            "Metadata sample_index values do not match "
            "the row indices of X_raw.npy."
        )

    if len(metadata) != len(X):
        raise ValueError(
            "Raw data and metadata row counts do not match."
        )

    print("Total windows:", len(metadata))
    print("Unique participants:", metadata["patient_id"].nunique())
    print("Unique tasks:", metadata["task"].nunique())
    print("Unique wrists:", metadata["wrist"].nunique())

    return X, metadata, folds


# ============================================================
# 4. VALIDATE PATIENT-LEVEL FOLDS
# ============================================================

def validate_folds(folds, metadata):

    print_section("VALIDATING FIVE-FOLD PATIENT ASSIGNMENTS")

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
    folds["fold"] = pd.to_numeric(
        folds["fold"], errors="raise"
    ).astype(int)

    if folds.duplicated(["fold", "patient_id"]).any():
        raise ValueError(
            "A participant has duplicate assignments in a fold."
        )

    if set(folds["split"].unique()) != {
        "train", "validation", "test"
    }:
        raise ValueError("Unexpected split names in fold file.")

    fold_counts = folds.groupby("patient_id")["fold"].nunique()

    if not (fold_counts == 5).all():
        raise ValueError(
            "Every participant must have an assignment "
            "in all five folds."
        )

    metadata_patients = set(metadata["patient_id"].unique())
    fold_patients = set(folds["patient_id"].unique())

    if metadata_patients != fold_patients:
        raise ValueError(
            "Participant IDs in metadata and fold assignments differ."
        )

    # Verify each participant has exactly one split per fold.
    for fold_number in sorted(folds["fold"].unique()):

        current = folds[folds["fold"] == fold_number]

        if current["patient_id"].nunique() != len(current):
            raise ValueError(
                f"Duplicate participant assignment in fold {fold_number}."
            )

        print(
            f"Fold {fold_number}: "
            f"{current['split'].value_counts().to_dict()}"
        )

    print("Five-fold participant assignments validated.")

    return folds


# ============================================================
# 5. TIME-DOMAIN FEATURES
# ============================================================

def extract_time_features(signal):

    signal = np.asarray(signal, dtype=np.float64)

    features = {
        "mean": float(np.mean(signal)),
        "std": float(np.std(signal)),
        "rms": float(np.sqrt(np.mean(signal ** 2))),
        "mean_abs": float(np.mean(np.abs(signal))),
    }

    return features


def extract_window_time_features(sequence):

    result = {}

    for channel_index, channel_name in enumerate(CHANNEL_NAMES):

        signal = sequence[:, channel_index]

        channel_features = extract_time_features(signal)

        for feature_name, value in channel_features.items():

            result[f"{channel_name}_{feature_name}"] = value

    return result


# ============================================================
# 6. FREQUENCY-DOMAIN FEATURES
# ============================================================

def calculate_spectral_entropy(psd):

    total_power = np.sum(psd)

    if total_power <= 0:
        return np.nan

    probabilities = psd / total_power
    probabilities = probabilities[probabilities > 0]

    if len(probabilities) <= 1:
        return 0.0

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return float(
        entropy / np.log2(len(probabilities))
    )


def extract_channel_frequency_features(signal):

    signal = np.asarray(signal, dtype=np.float64)

    if not np.isfinite(signal).all():
        raise ValueError("NaN or Inf detected in sensor signal.")

    signal = detrend(signal, type="linear")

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
        raise ValueError("Insufficient frequency bins.")

    total_power = float(
        np.trapezoid(psd, frequencies)
    )

    if total_power > 0:

        centroid = float(
            np.sum(frequencies * psd) / np.sum(psd)
        )

        bandwidth = float(
            np.sqrt(
                np.sum(
                    ((frequencies - centroid) ** 2) * psd
                ) / np.sum(psd)
            )
        )

        dominant_index = int(np.argmax(psd))

        dominant_frequency = float(
            frequencies[dominant_index]
        )

        peak_psd = float(psd[dominant_index])

        entropy = calculate_spectral_entropy(psd)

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
            relative_power = band_power / total_power
        else:
            relative_power = np.nan

        features[f"{band_name}_absolute_power"] = band_power
        features[f"{band_name}_relative_power"] = float(
            relative_power
        )

    return features


def extract_window_frequency_features(sequence):

    result = {}

    for channel_index, channel_name in enumerate(CHANNEL_NAMES):

        signal = sequence[:, channel_index]

        channel_features = extract_channel_frequency_features(
            signal
        )

        for feature_name, value in channel_features.items():

            result[f"{channel_name}_{feature_name}"] = value

    return result


# ============================================================
# 7. GENERATE FEATURE DATASETS IN BATCHES
# ============================================================

def generate_features(X, metadata, folds):

    print_section("GENERATING FEATURES FOR ALL WINDOWS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    time_path = OUTPUT_DIR / "time_domain_features.csv"
    frequency_path = OUTPUT_DIR / "frequency_domain_features.csv"
    combined_path = OUTPUT_DIR / "combined_features.csv"

    # Start fresh output files.
    for path in [time_path, frequency_path, combined_path]:
        if path.exists():
            path.unlink()

    metadata = (
        metadata.sort_values("sample_index")
        .reset_index(drop=True)
    )

    total_windows = len(metadata)

    time_feature_count = 24
    frequency_feature_count = 96

    for start in range(0, total_windows, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_windows)

        batch_metadata = metadata.iloc[start:end]

        indices = batch_metadata[
            "sample_index"
        ].to_numpy(dtype=np.int64)

        batch_sequences = np.asarray(
            X[indices],
            dtype=np.float64,
        )

        if not np.isfinite(batch_sequences).all():
            raise ValueError(
                f"Non-finite sensor values in batch {start}:{end}"
            )

        time_rows = []
        frequency_rows = []
        combined_rows = []

        for local_index, sample_index in enumerate(indices):

            sequence = batch_sequences[local_index]
            metadata_row = batch_metadata.iloc[local_index]

            base = {
                "sample_index": int(sample_index),
                "patient_id": str(metadata_row["patient_id"]),
                "true_class": str(metadata_row["condition"]),
                "label": int(metadata_row["label"]),
                "task": str(metadata_row["task"]),
                "wrist": str(metadata_row["wrist"]),
            }

            time_features = extract_window_time_features(sequence)

            frequency_features = (
                extract_window_frequency_features(sequence)
            )

            time_row = {**base, **time_features}

            frequency_row = {
                **base,
                **frequency_features,
            }

            combined_row = {
                **base,
                **time_features,
                **frequency_features,
            }

            time_rows.append(time_row)
            frequency_rows.append(frequency_row)
            combined_rows.append(combined_row)

        # Write one batch at a time to avoid keeping the
        # entire feature dataset in memory.
        batch_time_df = pd.DataFrame(time_rows)
        batch_frequency_df = pd.DataFrame(frequency_rows)
        batch_combined_df = pd.DataFrame(combined_rows)

        write_header = (start == 0)

        batch_time_df.to_csv(
            time_path,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
        )

        batch_frequency_df.to_csv(
            frequency_path,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
        )

        batch_combined_df.to_csv(
            combined_path,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
        )

        print(
            f"Processed {end:,}/{total_windows:,} windows "
            f"({100 * end / total_windows:.1f}%)"
        )

    return time_path, frequency_path, combined_path


# ============================================================
# 8. VALIDATE OUTPUT DATASETS
# ============================================================

def validate_output(path, expected_feature_count):

    df = pd.read_csv(path)

    actual_features = [
        column for column in df.columns
        if column not in METADATA_COLUMNS
    ]

    if len(df) != 42210:
        raise RuntimeError(
            f"Incorrect row count in {path.name}: {len(df)}"
        )

    if len(actual_features) != expected_feature_count:
        raise RuntimeError(
            f"Expected {expected_feature_count} features in "
            f"{path.name}, found {len(actual_features)}"
        )

    if df["sample_index"].duplicated().any():
        raise RuntimeError(
            f"Duplicate sample indices in {path.name}"
        )

    numeric = df[actual_features].select_dtypes(
        include=[np.number]
    )

    infinite_count = int(
        np.isinf(numeric.to_numpy()).sum()
    )

    missing_count = int(
        numeric.isna().sum().sum()
    )

    if infinite_count > 0:
        raise RuntimeError(
            f"Infinite values found in {path.name}"
        )

    print(f"\nValidated: {path.name}")
    print("Rows:", len(df))
    print("Features:", len(actual_features))
    print("Participants:", df["patient_id"].nunique())
    print("Missing feature values:", missing_count)
    print("Infinite feature values:", infinite_count)

    return {
        "file": path.name,
        "rows": len(df),
        "features": len(actual_features),
        "participants": int(df["patient_id"].nunique()),
        "missing_feature_values": missing_count,
        "infinite_feature_values": infinite_count,
    }


# ============================================================
# 9. SAVE SUMMARY AND FOLD ASSIGNMENTS
# ============================================================

def save_summary(folds, validation_results):

    folds_path = OUTPUT_DIR / "patient_fold_assignments.csv"

    folds.to_csv(
        folds_path,
        index=False,
    )

    summary = {
        "project": "NeuroScreen",
        "dataset": "PADS",
        "total_windows": 42210,
        "participants": 469,
        "sampling_rate_hz": SAMPLING_RATE,
        "window_samples": WINDOW_LENGTH,
        "window_duration_seconds": WINDOW_LENGTH / SAMPLING_RATE,
        "channels": CHANNEL_NAMES,
        "time_domain_features_per_window": 24,
        "frequency_domain_features_per_window": 96,
        "combined_features_per_window": 120,
        "welch": {
            "segment_length": WELCH_SEGMENT_LENGTH,
            "overlap": WELCH_OVERLAP,
            "frequency_resolution_hz": (
                SAMPLING_RATE / WELCH_SEGMENT_LENGTH
            ),
            "frequency_bands_hz": FREQUENCY_BANDS,
        },
        "folds": 5,
        "feature_validation": validation_results,
        "note": (
            "Per-window features. Both wrists are retained as "
            "separate observations. Patient-level fold assignments "
            "must be used to prevent participant leakage."
        ),
    }

    summary_path = OUTPUT_DIR / "feature_dataset_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nSaved fold assignments:", folds_path)
    print("Saved summary:", summary_path)


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NEUROSCREEN - FULL PADS FEATURE ENGINEERING")
    print("=" * 70)

    print("Project root:", PROJECT_ROOT)
    print("Output directory:", OUTPUT_DIR)

    X, metadata, folds = load_data()

    folds = validate_folds(folds, metadata)

    time_path, frequency_path, combined_path = (
        generate_features(X, metadata, folds)
    )

    print_section("VALIDATING GENERATED FEATURE DATASETS")

    validation_results = [
        validate_output(time_path, 24),
        validate_output(frequency_path, 96),
        validate_output(combined_path, 120),
    ]

    save_summary(folds, validation_results)

    print_section("FEATURE ENGINEERING COMPLETED")

    print("All 42,210 windows processed.")
    print("Time-domain features: 24")
    print("Frequency-domain features: 96")
    print("Combined features: 120")

    print("\nOutput folder:")
    print(OUTPUT_DIR)

    print(
        "\nNo model training has been performed. "
        "Use patient-level folds for all future experiments."
    )


if __name__ == "__main__":
    main()
