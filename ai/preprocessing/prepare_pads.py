"""
NeuroScreen - PADS Dataset Preparation

Phase 3:
    Convert the raw PADS Parkinson's disease smartwatch dataset
    into a machine-learning-ready feature dataset.

Initial ML task:
    Healthy       -> 0
    Parkinson's   -> 1

Important:
    - Only Healthy and Parkinson's participants are used initially.
    - Other Movement Disorders, Essential Tremor,
      Atypical Parkinsonism and Multiple Sclerosis are excluded
      from this first binary experiment.
    - Train/validation/test splitting is performed at PATIENT level
      to prevent data leakage.
    - Original PADS files are never modified.

Input:
    data/pads/raw/pads-parkinsons-disease-smartwatch-dataset-1.0.0/

Output:
    ai/datasets/processed/pads/
        all_features.csv
        train.csv
        validation.csv
        test.csv
        patient_metadata.csv
        split_summary.csv
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pads"
    / "raw"
    / "pads-parkinsons-disease-smartwatch-dataset-1.0.0"
)

PATIENTS_DIR = DATASET_ROOT / "patients"
MOVEMENT_DIR = DATASET_ROOT / "movement"
TIMESERIES_DIR = MOVEMENT_DIR / "timeseries"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "processed"
    / "pads"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

SUPPORTED_CONDITIONS = {
    "Healthy": 0,
    "Parkinson's": 1,
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_section(title: str) -> None:
    """Print a formatted section heading."""
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def safe_float(value: Any) -> float:
    """Convert a value to float safely."""
    try:
        number = float(value)

        if not math.isfinite(number):
            return 0.0

        return number

    except (TypeError, ValueError):
        return 0.0


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset() -> None:
    """Validate that all required PADS directories exist."""

    print_section("DATASET VALIDATION")

    required_paths = [
        DATASET_ROOT,
        PATIENTS_DIR,
        MOVEMENT_DIR,
        TIMESERIES_DIR,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset path does not exist:\n{path}"
            )

        print(f"OK : {path}")

    patient_count = len(
        list(PATIENTS_DIR.glob("patient_*.json"))
    )

    observation_count = len(
        list(MOVEMENT_DIR.glob("observation_*.json"))
    )

    timeseries_count = len(
        list(TIMESERIES_DIR.glob("*.txt"))
    )

    print()
    print(f"Patient JSON files       : {patient_count}")
    print(f"Observation JSON files   : {observation_count}")
    print(f"Time-series TXT files    : {timeseries_count}")


# ============================================================
# PATIENT LOADING
# ============================================================

def load_patients() -> pd.DataFrame:
    """
    Load patient information.

    Only Healthy and Parkinson's participants are retained
    for the first binary classification experiment.
    """

    print_section("LOADING PATIENT INFORMATION")

    rows: list[dict[str, Any]] = []

    patient_files = sorted(
        PATIENTS_DIR.glob("patient_*.json")
    )

    for patient_file in patient_files:

        try:
            patient = load_json(patient_file)
        except (json.JSONDecodeError, OSError) as exc:
            print(
                f"WARNING: Could not read {patient_file.name}: {exc}"
            )
            continue

        patient_id = str(patient.get("id", "")).strip()
        condition = str(patient.get("condition", "")).strip()

        if condition not in SUPPORTED_CONDITIONS:
            continue

        rows.append(
            {
                "patient_id": patient_id,
                "condition": condition,
                "label": SUPPORTED_CONDITIONS[condition],
                "age": safe_float(patient.get("age")),
                "gender": patient.get("gender", "unknown"),
                "handedness": patient.get(
                    "handedness",
                    "unknown",
                ),
            }
        )

    if not rows:
        raise RuntimeError(
            "No Healthy/Parkinson's patients were found."
        )

    patients_df = pd.DataFrame(rows)

    patients_df = patients_df.sort_values(
        "patient_id"
    ).reset_index(drop=True)

    print(
        f"Total Healthy/Parkinson's participants: "
        f"{len(patients_df)}"
    )

    print()
    print("Condition distribution:")

    condition_counts = (
        patients_df["condition"]
        .value_counts()
        .sort_index()
    )

    for condition, count in condition_counts.items():
        print(f"  {condition}: {count}")

    return patients_df


# ============================================================
# TIME-SERIES FEATURE EXTRACTION
# ============================================================

def calculate_features(
    data: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    """
    Calculate statistical features for one sensor channel.

    Features:
        mean
        std
        min
        max
        median
        range
        RMS
        energy
    """

    if data.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_median": 0.0,
            f"{prefix}_range": 0.0,
            f"{prefix}_rms": 0.0,
            f"{prefix}_energy": 0.0,
        }

    data = np.asarray(
        data,
        dtype=np.float64,
    )

    data = np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    mean_value = float(np.mean(data))
    std_value = float(np.std(data))
    min_value = float(np.min(data))
    max_value = float(np.max(data))
    median_value = float(np.median(data))
    range_value = max_value - min_value

    rms_value = float(
        np.sqrt(np.mean(np.square(data)))
    )

    energy_value = float(
        np.sum(np.square(data))
    )

    return {
        f"{prefix}_mean": mean_value,
        f"{prefix}_std": std_value,
        f"{prefix}_min": min_value,
        f"{prefix}_max": max_value,
        f"{prefix}_median": median_value,
        f"{prefix}_range": range_value,
        f"{prefix}_rms": rms_value,
        f"{prefix}_energy": energy_value,
    }


def calculate_magnitude_features(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    """
    Calculate magnitude-based features.

    Magnitude:

        sqrt(x² + y² + z²)

    This gives us an orientation-independent representation
    of overall movement intensity.
    """

    magnitude = np.sqrt(
        np.square(x)
        + np.square(y)
        + np.square(z)
    )

    return calculate_features(
        magnitude,
        prefix,
    )


def read_timeseries_file(
    path: Path,
) -> pd.DataFrame:
    """
    Read one PADS time-series TXT file.

    Expected columns:

        Time
        Accelerometer_X
        Accelerometer_Y
        Accelerometer_Z
        Gyroscope_X
        Gyroscope_Y
        Gyroscope_Z
    """

    columns = [
        "Time",
        "Accelerometer_X",
        "Accelerometer_Y",
        "Accelerometer_Z",
        "Gyroscope_X",
        "Gyroscope_Y",
        "Gyroscope_Z",
    ]

    try:

        data = pd.read_csv(
            path,
            header=None,
            names=columns,
        )

    except Exception as exc:
        raise RuntimeError(
            f"Could not read time-series file {path}: {exc}"
        ) from exc

    if data.empty:
        raise ValueError(
            f"Time-series file is empty: {path}"
        )

    for column in columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.dropna()

    if data.empty:
        raise ValueError(
            f"No valid numeric data found in: {path}"
        )

    return data


# ============================================================
# FEATURE EXTRACTION FOR ONE RECORDING
# ============================================================

def extract_recording_features(
    timeseries_path: Path,
) -> dict[str, float]:
    """
    Extract statistical features from one wrist recording.
    """

    data = read_timeseries_file(
        timeseries_path
    )

    accel_x = data["Accelerometer_X"].to_numpy()
    accel_y = data["Accelerometer_Y"].to_numpy()
    accel_z = data["Accelerometer_Z"].to_numpy()

    gyro_x = data["Gyroscope_X"].to_numpy()
    gyro_y = data["Gyroscope_Y"].to_numpy()
    gyro_z = data["Gyroscope_Z"].to_numpy()

    features: dict[str, float] = {}

    # Accelerometer
    features.update(
        calculate_features(
            accel_x,
            "accel_x",
        )
    )

    features.update(
        calculate_features(
            accel_y,
            "accel_y",
        )
    )

    features.update(
        calculate_features(
            accel_z,
            "accel_z",
        )
    )

    # Gyroscope
    features.update(
        calculate_features(
            gyro_x,
            "gyro_x",
        )
    )

    features.update(
        calculate_features(
            gyro_y,
            "gyro_y",
        )
    )

    features.update(
        calculate_features(
            gyro_z,
            "gyro_z",
        )
    )

    # Overall movement magnitudes
    features.update(
        calculate_magnitude_features(
            accel_x,
            accel_y,
            accel_z,
            "accel_magnitude",
        )
    )

    features.update(
        calculate_magnitude_features(
            gyro_x,
            gyro_y,
            gyro_z,
            "gyro_magnitude",
        )
    )

    # Number of samples
    features["num_samples"] = float(
        len(data)
    )

    return features


# ============================================================
# MOVEMENT JSON PROCESSING
# ============================================================

def process_observation(
    observation_path: Path,
    patient_lookup: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Process one observation JSON.

    Each observation can contain multiple assessment tasks
    and both left/right wrist recordings.
    """

    observation = load_json(
        observation_path
    )

    patient_id = str(
        observation.get("subject_id", "")
    ).strip()

    if patient_id not in patient_lookup:
        return []

    patient_info = patient_lookup[patient_id]

    sampling_rate = observation.get(
        "sampling_rate",
        100,
    )

    rows: list[dict[str, Any]] = []

    sessions = observation.get(
        "session",
        [],
    )

    for session in sessions:

        task_name = str(
            session.get(
                "record_name",
                "Unknown",
            )
        )

        records = session.get(
            "records",
            [],
        )

        for record in records:

            device_location = str(
                record.get(
                    "device_location",
                    "Unknown",
                )
            )

            relative_file = record.get(
                "file_name"
            )

            if not relative_file:
                continue

            timeseries_path = (
                MOVEMENT_DIR / relative_file
            )

            if not timeseries_path.exists():
                print(
                    "WARNING: Missing time-series file:"
                )
                print(
                    f"  {timeseries_path}"
                )
                continue

            try:
                features = (
                    extract_recording_features(
                        timeseries_path
                    )
                )

            except Exception as exc:
                print(
                    f"WARNING: Failed processing "
                    f"{timeseries_path.name}: {exc}"
                )
                continue

            row: dict[str, Any] = {
                "patient_id": patient_id,
                "condition": patient_info[
                    "condition"
                ],
                "label": patient_info[
                    "label"
                ],
                "age": patient_info[
                    "age"
                ],
                "gender": patient_info[
                    "gender"
                ],
                "handedness": patient_info[
                    "handedness"
                ],
                "task": task_name,
                "wrist": device_location,
                "sampling_rate": sampling_rate,
                "source_file": str(
                    timeseries_path.relative_to(
                        PROJECT_ROOT
                    )
                ),
            }

            row.update(features)

            rows.append(row)

    return rows


# ============================================================
# BUILD FEATURE DATASET
# ============================================================

def build_feature_dataset(
    patients_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete recording-level feature dataset."""

    print_section(
        "EXTRACTING FEATURES FROM TIME-SERIES DATA"
    )

    patient_lookup = {
        row["patient_id"]: row.to_dict()
        for _, row in patients_df.iterrows()
    }

    observation_files = sorted(
        MOVEMENT_DIR.glob(
            "observation_*.json"
        )
    )

    print(
        f"Observation files found: "
        f"{len(observation_files)}"
    )

    print()
    print(
        "Processing Healthy/Parkinson's "
        "participants..."
    )

    all_rows: list[dict[str, Any]] = []

    processed_observations = 0

    for index, observation_path in enumerate(
        observation_files,
        start=1,
    ):

        rows = process_observation(
            observation_path,
            patient_lookup,
        )

        if rows:
            all_rows.extend(rows)
            processed_observations += 1

        if index % 25 == 0:
            print(
                f"  Processed {index}/"
                f"{len(observation_files)} "
                f"observation files..."
            )

    if not all_rows:
        raise RuntimeError(
            "No feature records were created."
        )

    features_df = pd.DataFrame(
        all_rows
    )

    print()
    print(
        f"Processed observations: "
        f"{processed_observations}"
    )

    print(
        f"Feature records created: "
        f"{len(features_df)}"
    )

    print(
        f"Unique patients: "
        f"{features_df['patient_id'].nunique()}"
    )

    return features_df


# ============================================================
# PATIENT-LEVEL DATA SPLIT
# ============================================================

def create_patient_splits(
    patients_df: pd.DataFrame,
) -> tuple[set[str], set[str], set[str]]:
    """
    Create patient-level train/validation/test splits.

    Approximate distribution:
        Train      70%
        Validation 15%
        Test       15%

    The same patient can NEVER appear in more than one split.
    """

    print_section(
        "CREATING PATIENT-LEVEL TRAIN / VALIDATION / TEST SPLIT"
    )

    patient_ids = patients_df[
        "patient_id"
    ].to_numpy()

    labels = patients_df[
        "label"
    ].to_numpy()

    train_ids, temp_ids, train_labels, temp_labels = (
        train_test_split(
            patient_ids,
            labels,
            test_size=(
                VALIDATION_SIZE
                + TEST_SIZE
            ),
            stratify=labels,
            random_state=RANDOM_STATE,
        )
    )

    # Validation and test are split equally
    validation_ids, test_ids = (
        train_test_split(
            temp_ids,
            test_size=0.50,
            stratify=temp_labels,
            random_state=RANDOM_STATE,
        )
    )

    train_set = set(train_ids)
    validation_set = set(validation_ids)
    test_set = set(test_ids)

    # Safety check
    assert train_set.isdisjoint(
        validation_set
    )

    assert train_set.isdisjoint(
        test_set
    )

    assert validation_set.isdisjoint(
        test_set
    )

    print(
        f"Training patients   : {len(train_set)}"
    )

    print(
        f"Validation patients : {len(validation_set)}"
    )

    print(
        f"Test patients       : {len(test_set)}"
    )

    print()
    print("Patient split percentages:")

    total = len(patients_df)

    print(
        f"  Train      : "
        f"{len(train_set) / total * 100:.2f}%"
    )

    print(
        f"  Validation : "
        f"{len(validation_set) / total * 100:.2f}%"
    )

    print(
        f"  Test       : "
        f"{len(test_set) / total * 100:.2f}%"
    )

    return (
        train_set,
        validation_set,
        test_set,
    )


# ============================================================
# APPLY SPLITS TO RECORDINGS
# ============================================================

def assign_split(
    patient_id: str,
    train_ids: set[str],
    validation_ids: set[str],
    test_ids: set[str],
) -> str:
    """Assign a recording to its patient-level split."""

    if patient_id in train_ids:
        return "train"

    if patient_id in validation_ids:
        return "validation"

    if patient_id in test_ids:
        return "test"

    raise ValueError(
        f"Patient {patient_id} does not belong "
        f"to any split."
    )


# ============================================================
# SAVE OUTPUT DATASETS
# ============================================================

def save_datasets(
    features_df: pd.DataFrame,
    patients_df: pd.DataFrame,
    train_ids: set[str],
    validation_ids: set[str],
    test_ids: set[str],
) -> None:
    """Save processed datasets."""

    print_section(
        "SAVING PROCESSED DATASETS"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features_df = features_df.copy()

    features_df["split"] = features_df[
        "patient_id"
    ].apply(
        lambda patient_id: assign_split(
            patient_id,
            train_ids,
            validation_ids,
            test_ids,
        )
    )

    # Save complete dataset
    all_path = (
        OUTPUT_DIR
        / "all_features.csv"
    )

    features_df.to_csv(
        all_path,
        index=False,
    )

    # Save split datasets
    train_df = features_df[
        features_df["split"] == "train"
    ].copy()

    validation_df = features_df[
        features_df["split"] == "validation"
    ].copy()

    test_df = features_df[
        features_df["split"] == "test"
    ].copy()

    train_path = (
        OUTPUT_DIR / "train.csv"
    )

    validation_path = (
        OUTPUT_DIR / "validation.csv"
    )

    test_path = (
        OUTPUT_DIR / "test.csv"
    )

    train_df.to_csv(
        train_path,
        index=False,
    )

    validation_df.to_csv(
        validation_path,
        index=False,
    )

    test_df.to_csv(
        test_path,
        index=False,
    )

    # Save patient metadata
    patient_metadata = patients_df.copy()

    patient_metadata["split"] = (
        patient_metadata["patient_id"]
        .apply(
            lambda patient_id: assign_split(
                patient_id,
                train_ids,
                validation_ids,
                test_ids,
            )
        )
    )

    metadata_path = (
        OUTPUT_DIR
        / "patient_metadata.csv"
    )

    patient_metadata.to_csv(
        metadata_path,
        index=False,
    )

    # Create summary table
    summary_rows: list[dict[str, Any]] = []

    for split_name, split_df in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:

        for condition, label in [
            ("Healthy", 0),
            ("Parkinson's", 1),
        ]:

            subset = split_df[
                split_df["label"] == label
            ]

            summary_rows.append(
                {
                    "split": split_name,
                    "condition": condition,
                    "label": label,
                    "unique_patients": subset[
                        "patient_id"
                    ].nunique(),
                    "recordings": len(
                        subset
                    ),
                }
            )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        OUTPUT_DIR
        / "split_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("Saved files:")

    for path in [
        all_path,
        train_path,
        validation_path,
        test_path,
        metadata_path,
        summary_path,
    ]:
        print(f"  {path}")

    print()
    print("Dataset sizes:")
    print(
        f"  All          : {len(features_df)}"
    )
    print(
        f"  Train        : {len(train_df)}"
    )
    print(
        f"  Validation   : {len(validation_df)}"
    )
    print(
        f"  Test         : {len(test_df)}"
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_output(
    features_df: pd.DataFrame,
) -> None:
    """Run safety checks on the generated dataset."""

    print_section(
        "FINAL DATASET VALIDATION"
    )

    # Check missing values in numerical features
    numeric_columns = (
        features_df.select_dtypes(
            include=[np.number]
        ).columns
    )

    missing_values = (
        features_df[numeric_columns]
        .isna()
        .sum()
        .sum()
    )

    print(
        f"Missing numerical values: "
        f"{missing_values}"
    )

    # Check infinite values
    numeric_values = (
        features_df[numeric_columns]
        .to_numpy()
    )

    infinite_values = np.isinf(
        numeric_values
    ).sum()

    print(
        f"Infinite numerical values: "
        f"{infinite_values}"
    )

    # Check patient overlap
    train_patients = set(
        features_df[
            features_df["split"] == "train"
        ]["patient_id"]
    )

    validation_patients = set(
        features_df[
            features_df["split"] == "validation"
        ]["patient_id"]
    )

    test_patients = set(
        features_df[
            features_df["split"] == "test"
        ]["patient_id"]
    )

    overlap_train_validation = (
        train_patients
        & validation_patients
    )

    overlap_train_test = (
        train_patients
        & test_patients
    )

    overlap_validation_test = (
        validation_patients
        & test_patients
    )

    print(
        f"Train/Validation patient overlap: "
        f"{len(overlap_train_validation)}"
    )

    print(
        f"Train/Test patient overlap: "
        f"{len(overlap_train_test)}"
    )

    print(
        f"Validation/Test patient overlap: "
        f"{len(overlap_validation_test)}"
    )

    assert missing_values == 0
    assert infinite_values == 0

    assert len(
        overlap_train_validation
    ) == 0

    assert len(
        overlap_train_test
    ) == 0

    assert len(
        overlap_validation_test
    ) == 0

    print()
    print(
        "All preprocessing validation checks PASSED."
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - PADS ML Dataset Preparation"
    )

    print()
    print(
        f"Dataset: {DATASET_ROOT}"
    )

    print(
        f"Output : {OUTPUT_DIR}"
    )

    # 1. Validate dataset
    validate_dataset()

    # 2. Load patients
    patients_df = load_patients()

    # 3. Extract features
    features_df = (
        build_feature_dataset(
            patients_df
        )
    )

    # 4. Create patient-level splits
    (
        train_ids,
        validation_ids,
        test_ids,
    ) = create_patient_splits(
        patients_df
    )

    # 5. Add split information
    features_df["split"] = (
        features_df["patient_id"]
        .apply(
            lambda patient_id: assign_split(
                patient_id,
                train_ids,
                validation_ids,
                test_ids,
            )
        )
    )

    # 6. Save datasets
    save_datasets(
        features_df,
        patients_df,
        train_ids,
        validation_ids,
        test_ids,
    )

    # 7. Validate output
    validate_output(
        features_df
    )

    print_section(
        "PHASE 3 DATA PREPARATION COMPLETE"
    )

    print(
        "The original PADS dataset was NOT modified."
    )

    print()
    print(
        "Next phase:"
    )

    print(
        "Model baseline training "
        "(Random Forest / Logistic Regression)"
    )


if __name__ == "__main__":
    main()