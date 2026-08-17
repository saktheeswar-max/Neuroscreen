"""
NeuroScreen - Raw Sensor Sequence Preparation

Phase 5.1

Purpose:
    Prepare raw accelerometer and gyroscope sequences from
    the PADS dataset for CNN, LSTM, and CNN-LSTM models.

Input:
    data/pads/raw/pads-parkinsons-disease-smartwatch-dataset-1.0.0/

Output:
    ai/datasets/sequences/pads/
        train_sequences.npz
        validation_sequences.npz
        test_sequences.npz
        sequence_metadata.csv
        sequence_summary.csv

Sequence shape:
    (512, 6)

Channels:
    0 - Accelerometer_X
    1 - Accelerometer_Y
    2 - Accelerometer_Z
    3 - Gyroscope_X
    4 - Gyroscope_Y
    5 - Gyroscope_Z

Sampling rate:
    100 Hz

Window duration:
    512 / 100 = 5.12 seconds

IMPORTANT:
    Patient-level train/validation/test separation is preserved.
    No patient is allowed to appear in more than one split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pads"
    / "raw"
    / "pads-parkinsons-disease-smartwatch-dataset-1.0.0"
)

PATIENTS_DIR = (
    DATASET_ROOT
    / "patients"
)

OBSERVATIONS_DIR = (
    DATASET_ROOT
    / "movement"
)

TIMESERIES_DIR = (
    OBSERVATIONS_DIR
    / "timeseries"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "processed"
    / "pads"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "sequences"
    / "pads"
)


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 512

SAMPLING_RATE = 100

WINDOW_SECONDS = (
    WINDOW_SIZE / SAMPLING_RATE
)

CHANNELS = [
    "Accelerometer_X",
    "Accelerometer_Y",
    "Accelerometer_Z",
    "Gyroscope_X",
    "Gyroscope_Y",
    "Gyroscope_Z",
]

CHANNEL_INDEX = {
    "Accelerometer_X": 1,
    "Accelerometer_Y": 2,
    "Accelerometer_Z": 3,
    "Gyroscope_X": 4,
    "Gyroscope_Y": 5,
    "Gyroscope_Z": 6,
}

RANDOM_STATE = 42


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset() -> None:
    """Verify that the expected PADS directories exist."""

    print()
    print("=" * 70)
    print("DATASET VALIDATION")
    print("=" * 70)

    required_paths = [
        DATASET_ROOT,
        PATIENTS_DIR,
        OBSERVATIONS_DIR,
        TIMESERIES_DIR,
    ]

    for path in required_paths:

        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found:\n{path}"
            )

        print(f"OK : {path}")


# ============================================================
# LOAD PATIENT INFORMATION
# ============================================================

def load_patient_information() -> dict[str, dict]:
    """
    Load Healthy/Parkinson's patient information.

    Returns:
        Dictionary indexed by patient ID.
    """

    print()
    print("=" * 70)
    print("LOADING PATIENT INFORMATION")
    print("=" * 70)

    patients: dict[str, dict] = {}

    patient_files = sorted(
        PATIENTS_DIR.glob("patient_*.json")
    )

    print(
        f"Patient files found: "
        f"{len(patient_files)}"
    )

    for path in patient_files:

        try:
            with path.open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

        except Exception as exc:
            print(
                f"WARNING: Could not read {path.name}: "
                f"{exc}"
            )
            continue

        patient_id = str(
            data.get("id", "")
        ).strip()

        condition = str(
            data.get("condition", "")
        ).strip()

        if not patient_id:
            continue

        # Only use the same two classes used by
        # the baseline ML pipeline.
        if condition not in {
            "Healthy",
            "Parkinson's",
        }:
            continue

        label = (
            1
            if condition == "Parkinson's"
            else 0
        )

        patients[patient_id] = {
            "patient_id": patient_id,
            "condition": condition,
            "label": label,
            "age": data.get("age"),
            "gender": data.get("gender"),
            "handedness": data.get(
                "handedness"
            ),
        }

    print(
        f"Healthy/Parkinson's patients: "
        f"{len(patients)}"
    )

    condition_counts = {}

    for patient in patients.values():

        condition = patient["condition"]

        condition_counts[condition] = (
            condition_counts.get(
                condition,
                0,
            )
            + 1
        )

    print()
    print("Condition distribution:")

    for condition, count in sorted(
        condition_counts.items()
    ):
        print(
            f"  {condition}: {count}"
        )

    return patients


# ============================================================
# LOAD PATIENT SPLITS
# ============================================================

def load_patient_splits() -> dict[str, str]:
    """
    Recover the exact patient-level train/validation/test
    split created during Phase 3.

    Returns:
        patient_id -> split
    """

    print()
    print("=" * 70)
    print("LOADING PATIENT-LEVEL SPLITS")
    print("=" * 70)

    metadata_path = (
        PROCESSED_DIR
        / "patient_metadata.csv"
    )

    if not metadata_path.exists():
        raise FileNotFoundError(
            "patient_metadata.csv not found:\n"
            f"{metadata_path}"
        )

    metadata = pd.read_csv(
        metadata_path
    )

    required_columns = {
        "patient_id",
        "split",
    }

    missing = (
        required_columns
        - set(metadata.columns)
    )

    if missing:
        raise ValueError(
            "patient_metadata.csv is missing "
            f"columns: {sorted(missing)}"
        )

    patient_splits: dict[str, str] = {}

    for _, row in metadata.iterrows():

        patient_id = str(
            row["patient_id"]
        ).strip()

        # PADS patient IDs use three digits (for example 001).
        # Pandas may interpret IDs such as 001 as the number 1
        # when reading patient_metadata.csv. Convert numeric
        # IDs back to the original three-digit PADS format.
        try:
            patient_id = str(
                int(float(patient_id))
            ).zfill(3)
        except ValueError:
            patient_id = patient_id.zfill(3)

        split = str(
            row["split"]
        ).strip().lower()

        if split not in {
            "train",
            "validation",
            "test",
        }:
            raise ValueError(
                f"Invalid split '{split}' "
                f"for patient {patient_id}"
            )

        patient_splits[patient_id] = split

    print(
        f"Patients with assigned split: "
        f"{len(patient_splits)}"
    )

    split_counts = {}

    for split in patient_splits.values():

        split_counts[split] = (
            split_counts.get(
                split,
                0,
            )
            + 1
        )

    print()
    print("Patient split distribution:")

    for split in [
        "train",
        "validation",
        "test",
    ]:

        print(
            f"  {split.capitalize():<12}: "
            f"{split_counts.get(split, 0)}"
        )

    return patient_splits


# ============================================================
# LOAD ONE TIME-SERIES FILE
# ============================================================

def load_timeseries(
    path: Path,
) -> np.ndarray:
    """
    Load one PADS time-series TXT file.

    Expected columns:

        Time
        Accelerometer_X
        Accelerometer_Y
        Accelerometer_Z
        Gyroscope_X
        Gyroscope_Y
        Gyroscope_Z

    Returns:
        Array with shape (samples, 6)
    """

    try:

        data = np.loadtxt(
            path,
            delimiter=",",
            dtype=np.float32,
        )

    except Exception as exc:

        raise RuntimeError(
            f"Could not load time-series file "
            f"{path}: {exc}"
        ) from exc

    if data.ndim == 1:

        if data.size != 7:

            raise ValueError(
                f"Unexpected number of columns "
                f"in {path.name}: "
                f"{data.size}"
            )

        data = data.reshape(
            1,
            -1,
        )

    if data.shape[1] != 7:

        raise ValueError(
            f"Expected 7 columns in "
            f"{path.name}, got "
            f"{data.shape[1]}"
        )

    # Remove Time column.
    sensor_data = data[
        :,
        1:7,
    ]

    return sensor_data.astype(
        np.float32
    )


# ============================================================
# CREATE WINDOWS
# ============================================================

def create_windows(
    sensor_data: np.ndarray,
) -> list[np.ndarray]:
    """
    Split a sensor recording into non-overlapping windows.

    Example:
        2048 samples
        window = 512

        -> 4 windows
    """

    total_samples = (
        sensor_data.shape[0]
    )

    windows: list[np.ndarray] = []

    number_of_windows = (
        total_samples
        // WINDOW_SIZE
    )

    for index in range(
        number_of_windows
    ):

        start = (
            index
            * WINDOW_SIZE
        )

        end = (
            start
            + WINDOW_SIZE
        )

        window = sensor_data[
            start:end
        ]

        if window.shape == (
            WINDOW_SIZE,
            6,
        ):

            windows.append(
                window
            )

    return windows


# ============================================================
# NORMALIZATION STATISTICS
# ============================================================

def calculate_training_statistics(
    train_sequences: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate per-channel mean and standard deviation
    using TRAINING data only.

    This prevents validation/test information from leaking
    into normalization.
    """

    if train_sequences.size == 0:
        raise ValueError(
            "Training sequences are empty."
        )

    mean = np.mean(
        train_sequences,
        axis=(0, 1),
    )

    std = np.std(
        train_sequences,
        axis=(0, 1),
    )

    # Protect against zero-variance channels.
    std = np.where(
        std < 1e-8,
        1.0,
        std,
    )

    return (
        mean.astype(np.float32),
        std.astype(np.float32),
    )


# ============================================================
# NORMALIZE SEQUENCES
# ============================================================

def normalize_sequences(
    sequences: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """
    Standardize each sensor channel using statistics
    calculated from training data only.
    """

    return (
        (
            sequences
            - mean.reshape(1, 1, -1)
        )
        / std.reshape(1, 1, -1)
    ).astype(
        np.float32
    )


# ============================================================
# BUILD SEQUENCE DATASET
# ============================================================

def build_sequences(
    patients: dict[str, dict],
    patient_splits: dict[str, str],
) -> tuple[
    dict[str, list[np.ndarray]],
    dict[str, list[int]],
    list[dict],
]:
    """
    Extract sequences from all relevant movement recordings.

    Returns:
        sequences_by_split
        labels_by_split
        metadata_records
    """

    print()
    print("=" * 70)
    print("EXTRACTING RAW SENSOR SEQUENCES")
    print("=" * 70)

    observation_files = sorted(
        OBSERVATIONS_DIR.glob(
            "observation_*.json"
        )
    )

    print(
        f"Observation files found: "
        f"{len(observation_files)}"
    )

    sequences_by_split = {
        "train": [],
        "validation": [],
        "test": [],
    }

    labels_by_split = {
        "train": [],
        "validation": [],
        "test": [],
    }

    metadata_records: list[dict] = []

    processed_observations = 0

    skipped_observations = 0

    total_windows = 0

    for observation_index, observation_path in enumerate(
        observation_files,
        start=1,
    ):

        try:

            with observation_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                observation = json.load(
                    file
                )

        except Exception as exc:

            print(
                f"WARNING: Could not read "
                f"{observation_path.name}: "
                f"{exc}"
            )

            skipped_observations += 1

            continue

        patient_id = str(
            observation.get(
                "subject_id",
                "",
            )
        ).strip()

        if patient_id not in patients:
            continue

        if patient_id not in patient_splits:
            continue

        split = patient_splits[
            patient_id
        ]

        patient_info = patients[
            patient_id
        ]

        sessions = observation.get(
            "session",
            [],
        )

        patient_record_count = 0

        for session in sessions:

            task = str(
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

                wrist = str(
                    record.get(
                        "device_location",
                        "Unknown",
                    )
                )

                file_name = record.get(
                    "file_name"
                )

                if not file_name:
                    continue

                # PADS file_name uses forward slashes.
                timeseries_path = (
                    TIMESERIES_DIR
                    / Path(file_name).name
                )

                if not timeseries_path.exists():

                    print(
                        "WARNING: Missing time-series:"
                        f" {timeseries_path.name}"
                    )

                    continue

                try:

                    sensor_data = (
                        load_timeseries(
                            timeseries_path
                        )
                    )

                    windows = (
                        create_windows(
                            sensor_data
                        )
                    )

                except Exception as exc:

                    print(
                        f"WARNING: Could not process "
                        f"{timeseries_path.name}: "
                        f"{exc}"
                    )

                    continue

                for window_index, window in enumerate(
                    windows
                ):

                    sequences_by_split[
                        split
                    ].append(
                        window
                    )

                    labels_by_split[
                        split
                    ].append(
                        patient_info[
                            "label"
                        ]
                    )

                    metadata_records.append(
                        {
                            "sequence_id":
                                len(
                                    metadata_records
                                ),

                            "patient_id":
                                patient_id,

                            "condition":
                                patient_info[
                                    "condition"
                                ],

                            "label":
                                patient_info[
                                    "label"
                                ],

                            "split":
                                split,

                            "task":
                                task,

                            "wrist":
                                wrist,

                            "window_index":
                                window_index,

                            "source_file":
                                timeseries_path.name,

                            "age":
                                patient_info[
                                    "age"
                                ],
                        }
                    )

                    patient_record_count += 1

                    total_windows += 1

        if patient_record_count > 0:

            processed_observations += 1

        if observation_index % 25 == 0:

            print(
                f"  Processed "
                f"{observation_index}/"
                f"{len(observation_files)} "
                f"observation files..."
            )

    print()
    print(
        f"Processed observations: "
        f"{processed_observations}"
    )

    print(
        f"Skipped observations: "
        f"{skipped_observations}"
    )

    print(
        f"Total windows created: "
        f"{total_windows}"
    )

    return (
        sequences_by_split,
        labels_by_split,
        metadata_records,
    )


# ============================================================
# CONVERT TO NUMPY ARRAYS
# ============================================================

def convert_to_arrays(
    sequences_by_split: dict[str, list[np.ndarray]],
    labels_by_split: dict[str, list[int]],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Convert sequence lists into NumPy arrays."""

    sequence_arrays = {}
    label_arrays = {}

    print()
    print("=" * 70)
    print("CREATING NUMPY ARRAYS")
    print("=" * 70)

    for split in [
        "train",
        "validation",
        "test",
    ]:

        sequences = sequences_by_split[
            split
        ]

        labels = labels_by_split[
            split
        ]

        if not sequences:

            raise ValueError(
                f"No sequences found for "
                f"{split} split."
            )

        array = np.stack(
            sequences
        ).astype(
            np.float32
        )

        label_array = np.asarray(
            labels,
            dtype=np.int64,
        )

        sequence_arrays[
            split
        ] = array

        label_arrays[
            split
        ] = label_array

        print(
            f"{split.capitalize():<12}: "
            f"{array.shape}"
        )

        print(
            f"  Labels: "
            f"{label_array.shape}"
        )

    return (
        sequence_arrays,
        label_arrays,
    )


# ============================================================
# PATIENT LEAKAGE VALIDATION
# ============================================================

def validate_patient_separation(
    metadata_records: list[dict],
) -> None:
    """
    Verify that no patient exists in multiple splits.
    """

    print()
    print("=" * 70)
    print("PATIENT-LEVEL LEAKAGE VALIDATION")
    print("=" * 70)

    metadata = pd.DataFrame(
        metadata_records
    )

    split_patients = {}

    for split in [
        "train",
        "validation",
        "test",
    ]:

        split_patients[
            split
        ] = set(
            metadata.loc[
                metadata["split"]
                == split,
                "patient_id",
            ].astype(str)
        )

    train_validation_overlap = (
        split_patients["train"]
        & split_patients["validation"]
    )

    train_test_overlap = (
        split_patients["train"]
        & split_patients["test"]
    )

    validation_test_overlap = (
        split_patients["validation"]
        & split_patients["test"]
    )

    print(
        "Train/Validation overlap: "
        f"{len(train_validation_overlap)}"
    )

    print(
        "Train/Test overlap: "
        f"{len(train_test_overlap)}"
    )

    print(
        "Validation/Test overlap: "
        f"{len(validation_test_overlap)}"
    )

    if (
        train_validation_overlap
        or train_test_overlap
        or validation_test_overlap
    ):

        raise RuntimeError(
            "PATIENT DATA LEAKAGE DETECTED!"
        )

    print()
    print(
        "Patient-level separation PASSED."
    )


# ============================================================
# LABEL VALIDATION
# ============================================================

def validate_labels(
    label_arrays: dict[str, np.ndarray],
) -> None:
    """Display and validate class distributions."""

    print()
    print("=" * 70)
    print("LABEL DISTRIBUTION")
    print("=" * 70)

    for split in [
        "train",
        "validation",
        "test",
    ]:

        labels = label_arrays[
            split
        ]

        healthy = int(
            np.sum(
                labels == 0
            )
        )

        parkinsons = int(
            np.sum(
                labels == 1
            )
        )

        print()
        print(
            f"{split.capitalize()}:"
        )

        print(
            f"  Healthy     : "
            f"{healthy}"
        )

        print(
            f"  Parkinson's : "
            f"{parkinsons}"
        )

        if healthy == 0 or parkinsons == 0:

            print(
                "WARNING: One class is absent "
                f"from the {split} split."
            )


# ============================================================
# SAVE DATASETS
# ============================================================

def save_datasets(
    sequence_arrays: dict[str, np.ndarray],
    label_arrays: dict[str, np.ndarray],
    metadata_records: list[dict],
    mean: np.ndarray,
    std: np.ndarray,
) -> None:
    """Normalize and save sequence datasets."""

    print()
    print("=" * 70)
    print("NORMALIZING SEQUENCES")
    print("=" * 70)

    normalized_arrays = {}

    for split in [
        "train",
        "validation",
        "test",
    ]:

        normalized = normalize_sequences(
            sequence_arrays[
                split
            ],
            mean,
            std,
        )

        normalized_arrays[
            split
        ] = normalized

        print(
            f"{split.capitalize():<12}: "
            f"{normalized.shape}"
        )

    # --------------------------------------------------------
    # Save NPZ files
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SAVING SEQUENCE DATASETS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split in [
        "train",
        "validation",
        "test",
    ]:

        output_path = (
            OUTPUT_DIR
            / f"{split}_sequences.npz"
        )

        np.savez_compressed(
            output_path,
            X=normalized_arrays[
                split
            ],
            y=label_arrays[
                split
            ],
        )

        print(
            f"Saved {split}:\n"
            f"  {output_path}"
        )

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata_df = pd.DataFrame(
        metadata_records
    )

    metadata_path = (
        OUTPUT_DIR
        / "sequence_metadata.csv"
    )

    metadata_df.to_csv(
        metadata_path,
        index=False,
    )

    print()
    print(
        f"Saved sequence metadata:\n"
        f"  {metadata_path}"
    )

    # --------------------------------------------------------
    # Save normalization statistics
    # --------------------------------------------------------

    normalization_df = pd.DataFrame(
        {
            "channel": CHANNELS,
            "mean": mean,
            "std": std,
        }
    )

    normalization_path = (
        OUTPUT_DIR
        / "normalization_statistics.csv"
    )

    normalization_df.to_csv(
        normalization_path,
        index=False,
    )

    print(
        f"Saved normalization statistics:\n"
        f"  {normalization_path}"
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary_rows = []

    for split in [
        "train",
        "validation",
        "test",
    ]:

        X = normalized_arrays[
            split
        ]

        y = label_arrays[
            split
        ]

        summary_rows.append(
            {
                "split":
                    split,

                "sequences":
                    X.shape[0],

                "timesteps":
                    X.shape[1],

                "channels":
                    X.shape[2],

                "healthy":
                    int(
                        np.sum(
                            y == 0
                        )
                    ),

                "parkinsons":
                    int(
                        np.sum(
                            y == 1
                        )
                    ),
            }
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        OUTPUT_DIR
        / "sequence_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print(
        f"Saved sequence summary:\n"
        f"  {summary_path}"
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

def final_validation(
    sequence_arrays: dict[str, np.ndarray],
    label_arrays: dict[str, np.ndarray],
    metadata_records: list[dict],
) -> None:
    """Run final dataset validation."""

    print()
    print("=" * 70)
    print("FINAL SEQUENCE DATASET VALIDATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Shape validation
    # --------------------------------------------------------

    for split in [
        "train",
        "validation",
        "test",
    ]:

        X = sequence_arrays[
            split
        ]

        y = label_arrays[
            split
        ]

        expected_shape = (
            X.shape[0],
            WINDOW_SIZE,
            6,
        )

        if X.shape != expected_shape:

            raise ValueError(
                f"{split} has unexpected "
                f"shape {X.shape}. "
                f"Expected {expected_shape}."
            )

        if len(y) != X.shape[0]:

            raise ValueError(
                f"{split}: number of labels "
                f"does not match sequences."
            )

        print(
            f"{split.capitalize():<12}: "
            f"shape {X.shape} OK"
        )

    # --------------------------------------------------------
    # Numerical validation
    # --------------------------------------------------------

    for split in [
        "train",
        "validation",
        "test",
    ]:

        X = sequence_arrays[
            split
        ]

        if np.isnan(X).any():

            raise ValueError(
                f"NaN values found in "
                f"{split} sequences."
            )

        if np.isinf(X).any():

            raise ValueError(
                f"Infinite values found in "
                f"{split} sequences."
            )

    print(
        "NaN values: 0"
    )

    print(
        "Infinite values: 0"
    )

    # --------------------------------------------------------
    # Metadata count validation
    # --------------------------------------------------------

    metadata = pd.DataFrame(
        metadata_records
    )

    total_sequences = sum(
        sequence_arrays[
            split
        ].shape[0]
        for split in [
            "train",
            "validation",
            "test",
        ]
    )

    if len(metadata) != total_sequences:

        raise ValueError(
            "Metadata count does not match "
            "sequence count."
        )

    print(
        f"Metadata records: "
        f"{len(metadata)}"
    )

    print(
        f"Sequence records: "
        f"{total_sequences}"
    )

    # --------------------------------------------------------
    # Patient separation
    # --------------------------------------------------------

    validate_patient_separation(
        metadata_records
    )

    print()
    print(
        "All final sequence validation "
        "checks PASSED."
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - Raw Sensor "
        "Sequence Preparation"
    )

    print()
    print(
        f"Window size      : "
        f"{WINDOW_SIZE} samples"
    )

    print(
        f"Sampling rate    : "
        f"{SAMPLING_RATE} Hz"
    )

    print(
        f"Window duration  : "
        f"{WINDOW_SECONDS:.2f} seconds"
    )

    print(
        f"Channels         : "
        f"{len(CHANNELS)}"
    )

    print(
        "Channel names:"
    )

    for index, channel in enumerate(
        CHANNELS
    ):

        print(
            f"  {index}: {channel}"
        )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_dataset()

    # --------------------------------------------------------
    # Load patients
    # --------------------------------------------------------

    patients = (
        load_patient_information()
    )

    # --------------------------------------------------------
    # Load exact previous split
    # --------------------------------------------------------

    patient_splits = (
        load_patient_splits()
    )

    # --------------------------------------------------------
    # Make sure every selected patient
    # has a split.
    # --------------------------------------------------------

    missing_split_patients = (
        set(patients.keys())
        - set(patient_splits.keys())
    )

    if missing_split_patients:

        raise ValueError(
            "Some patients do not have "
            "a train/validation/test split:\n"
            f"{sorted(missing_split_patients)}"
        )

    # --------------------------------------------------------
    # Extract raw sequences
    # --------------------------------------------------------

    (
        sequences_by_split,
        labels_by_split,
        metadata_records,
    ) = build_sequences(
        patients,
        patient_splits,
    )

    # --------------------------------------------------------
    # Convert to arrays
    # --------------------------------------------------------

    (
        sequence_arrays,
        label_arrays,
    ) = convert_to_arrays(
        sequences_by_split,
        labels_by_split,
    )

    # --------------------------------------------------------
    # Validate labels
    # --------------------------------------------------------

    validate_labels(
        label_arrays
    )

    # --------------------------------------------------------
    # Calculate normalization from TRAIN ONLY
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "CALCULATING TRAINING NORMALIZATION "
        "STATISTICS"
    )
    print("=" * 70)

    mean, std = (
        calculate_training_statistics(
            sequence_arrays[
                "train"
            ]
        )
    )

    print()
    print("Training channel statistics:")

    for channel, channel_mean, channel_std in zip(
        CHANNELS,
        mean,
        std,
    ):

        print(
            f"  {channel:<18} "
            f"mean={channel_mean: .6f} "
            f"std={channel_std: .6f}"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_datasets(
        sequence_arrays,
        label_arrays,
        metadata_records,
        mean,
        std,
    )

    # --------------------------------------------------------
    # Final validation
    #
    # Validate the raw arrays before normalization.
    # The saved normalized data is also checked below.
    # --------------------------------------------------------

    final_validation(
        sequence_arrays,
        label_arrays,
        metadata_records,
    )

    # --------------------------------------------------------
    # Check normalized saved arrays
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "CHECKING NORMALIZED TRAINING DATA"
    )
    print("=" * 70)

    train_normalized = np.load(
        OUTPUT_DIR
        / "train_sequences.npz"
    )

    X_train_normalized = (
        train_normalized["X"]
    )

    if np.isnan(
        X_train_normalized
    ).any():

        raise ValueError(
            "NaN values found in "
            "normalized training data."
        )

    if np.isinf(
        X_train_normalized
    ).any():

        raise ValueError(
            "Infinite values found in "
            "normalized training data."
        )

    print(
        "Normalized training data: OK"
    )

    print(
        f"Normalized shape: "
        f"{X_train_normalized.shape}"
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "PHASE 5.1 SEQUENCE PREPARATION COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        "The raw PADS sensor signals are now ready "
        "for TensorFlow/Keras."
    )

    print()
    print(
        "Next phase:"
    )

    print(
        "1D CNN baseline training."
    )


if __name__ == "__main__":
    main()