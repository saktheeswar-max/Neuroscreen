
"""
NeuroScreen - PADS Multiclass Sequence Preparation
===================================================

Dataset:
    PADS Parkinson's Disease Smartwatch Dataset

Classes:
    0 - Healthy
    1 - Parkinson's
    2 - Essential Tremor
    3 - Atypical Parkinsonism
    4 - Multiple Sclerosis
    5 - Other Movement Disorders

Processing:
    - Both wrists are retained as separate recordings.
    - Every participant belongs to exactly one outer CV test fold.
    - All recordings/tasks/wrists of a participant stay together.
    - Each recording is windowed independently.
    - Six IMU channels are extracted; timestamp is excluded.
    - 512-sample windows with 50% overlap.
    - Normalization statistics are calculated from training windows only.
    - Five-fold patient-level stratified cross-validation.

Output:
    ai/datasets/multiclass/pads/

READ-ONLY INPUT:
    Original PADS dataset is never modified.

IMPORTANT:
    This script prepares the dataset. It does not train a model.
"""

import csv
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np

try:
    from sklearn.model_selection import StratifiedKFold
except ImportError:
    print("ERROR: scikit-learn is not installed.")
    print("Install it using: pip install scikit-learn")
    sys.exit(1)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pads"
    / "raw"
    / "pads-parkinsons-disease-smartwatch-dataset-1.0.0"
)

PATIENT_DIR = DATASET_ROOT / "patients"
MOVEMENT_DIR = DATASET_ROOT / "movement"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
)

FOLDS_DIR = OUTPUT_ROOT / "folds"
NORMALIZATION_DIR = OUTPUT_ROOT / "normalization"

# Signal configuration
WINDOW_SIZE = 512
WINDOW_OVERLAP = 0.50

STRIDE = int(WINDOW_SIZE * (1 - WINDOW_OVERLAP))

CHANNEL_NAMES = [
    "Accelerometer_X",
    "Accelerometer_Y",
    "Accelerometer_Z",
    "Gyroscope_X",
    "Gyroscope_Y",
    "Gyroscope_Z",
]

EXPECTED_COLUMNS = 7  # Time + six sensor channels

EXPECTED_SAMPLING_RATE = 100

NUMBER_OF_FOLDS = 5
RANDOM_STATE = 42

# Fixed label mapping
CLASS_TO_LABEL = {
    "Healthy": 0,
    "Parkinson's": 1,
    "Essential Tremor": 2,
    "Atypical Parkinsonism": 3,
    "Multiple Sclerosis": 4,
    "Other Movement Disorders": 5,
}

LABEL_TO_CLASS = {
    value: key
    for key, value in CLASS_TO_LABEL.items()
}


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def ensure_directories():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    NORMALIZATION_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_patient_id(value):
    return str(value).zfill(3)


# ============================================================
# 3. LOAD PATIENT METADATA
# ============================================================

def load_patients():
    section("STEP 1 - LOADING PATIENT METADATA")

    patients = {}

    patient_files = sorted(
        PATIENT_DIR.glob("patient_*.json")
    )

    for path in patient_files:
        data = load_json(path)

        patient_id = get_patient_id(data["id"])
        condition = data.get("condition")

        if condition not in CLASS_TO_LABEL:
            raise ValueError(
                f"Unknown diagnosis '{condition}' "
                f"in {path.name}"
            )

        if patient_id in patients:
            raise ValueError(
                f"Duplicate patient ID: {patient_id}"
            )

        patients[patient_id] = {
            "condition": condition,
            "label": CLASS_TO_LABEL[condition],
            "age": data.get("age"),
            "gender": data.get("gender"),
            "handedness": data.get("handedness"),
        }

    print(f"Patients loaded: {len(patients)}")

    counts = Counter(
        p["condition"] for p in patients.values()
    )

    for condition in CLASS_TO_LABEL:
        print(
            f"{condition:<35} "
            f"{counts[condition]:>5}"
        )

    missing_classes = [
        condition
        for condition in CLASS_TO_LABEL
        if counts[condition] == 0
    ]

    if missing_classes:
        raise ValueError(
            f"Missing classes: {missing_classes}"
        )

    return patients


# ============================================================
# 4. DISCOVER ALL RECORDINGS
# ============================================================

def discover_recordings(patients):
    section("STEP 2 - DISCOVERING MOVEMENT RECORDINGS")

    observations = sorted(
        MOVEMENT_DIR.glob("observation_*.json")
    )

    recordings = []
    seen_subjects = set()
    seen_files = set()

    for observation_path in observations:
        observation = load_json(observation_path)

        patient_id = get_patient_id(
            observation.get("subject_id")
        )

        if patient_id not in patients:
            raise ValueError(
                f"Observation has no patient metadata: "
                f"{patient_id}"
            )

        seen_subjects.add(patient_id)

        sessions = observation.get("session", [])

        for session in sessions:
            task = session.get("record_name", "UNKNOWN")

            declared_rows = session.get("rows")

            for record in session.get("records", []):
                wrist = record.get("device_location")
                filename = record.get("file_name")

                if wrist not in {"LeftWrist", "RightWrist"}:
                    raise ValueError(
                        f"Unexpected wrist: {patient_id}, {wrist}"
                    )

                if not filename:
                    raise ValueError(
                        f"Missing recording filename for {patient_id}"
                    )

                if filename in seen_files:
                    raise ValueError(
                        f"Duplicate recording reference: {filename}"
                    )

                seen_files.add(filename)

                recording_path = MOVEMENT_DIR / filename

                if not recording_path.is_file():
                    raise FileNotFoundError(
                        f"Recording not found: {recording_path}"
                    )

                if not isinstance(declared_rows, int):
                    raise ValueError(
                        f"Invalid row metadata: {filename}"
                    )

                if declared_rows < WINDOW_SIZE:
                    print(
                        f"[SKIP] Recording too short: {filename}"
                    )
                    continue

                patient = patients[patient_id]

                number_of_windows = (
                    (declared_rows - WINDOW_SIZE) // STRIDE
                ) + 1

                recordings.append({
                    "patient_id": patient_id,
                    "condition": patient["condition"],
                    "label": patient["label"],
                    "age": patient["age"],
                    "gender": patient["gender"],
                    "handedness": patient["handedness"],
                    "task": task,
                    "wrist": wrist,
                    "source_file": filename,
                    "recording_path": recording_path,
                    "declared_rows": declared_rows,
                    "number_of_windows": number_of_windows,
                })

    missing_observations = (
        set(patients.keys()) - seen_subjects
    )

    if missing_observations:
        raise ValueError(
            "Patients without observations: "
            f"{sorted(missing_observations)}"
        )

    recordings.sort(
        key=lambda item: (
            item["patient_id"],
            item["task"],
            item["wrist"],
            item["source_file"],
        )
    )

    print(f"Observation files: {len(observations)}")
    print(f"Unique participants mapped: {len(seen_subjects)}")
    print(f"Recording files discovered: {len(recordings)}")

    wrist_counts = Counter(
        record["wrist"] for record in recordings
    )

    print("\nWrist recording counts:")

    for wrist, count in wrist_counts.items():
        print(f"{wrist}: {count}")

    return recordings


# ============================================================
# 5. CREATE PATIENT-LEVEL CROSS-VALIDATION FOLDS
# ============================================================

def create_patient_folds(patients):
    section("STEP 3 - CREATING PATIENT-LEVEL FOLDS")

    patient_ids = np.array(sorted(patients.keys()))

    labels = np.array([
        patients[pid]["label"]
        for pid in patient_ids
    ])

    splitter = StratifiedKFold(
        n_splits=NUMBER_OF_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_assignments = {}
    fold_definitions = {}

    for fold_number, (train_val_idx, test_idx) in enumerate(
        splitter.split(patient_ids, labels),
        start=1,
    ):
        train_val_ids = patient_ids[train_val_idx]
        test_ids = patient_ids[test_idx]

        # Create an inner validation split using only
        # the outer training participants.
        inner_labels = np.array([
            patients[pid]["label"]
            for pid in train_val_ids
        ])

        inner_splitter = StratifiedKFold(
            n_splits=4,
            shuffle=True,
            random_state=RANDOM_STATE + fold_number,
        )

        inner_train_idx, val_idx = next(
            inner_splitter.split(train_val_ids, inner_labels)
        )

        train_ids = train_val_ids[inner_train_idx]
        val_ids = train_val_ids[val_idx]

        train_set = set(train_ids)
        val_set = set(val_ids)
        test_set = set(test_ids)

        # Strict participant separation
        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)

        fold_definitions[fold_number] = {
            "train": train_set,
            "validation": val_set,
            "test": test_set,
        }

        for pid in train_set:
            fold_assignments[(fold_number, pid)] = "train"

        for pid in val_set:
            fold_assignments[(fold_number, pid)] = "validation"

        for pid in test_set:
            fold_assignments[(fold_number, pid)] = "test"

        print(f"\nFold {fold_number}")
        print(f"  Training participants:   {len(train_set)}")
        print(f"  Validation participants: {len(val_set)}")
        print(f"  Test participants:       {len(test_set)}")

        for split_name, split_ids in [
            ("train", train_set),
            ("validation", val_set),
            ("test", test_set),
        ]:
            class_counts = Counter(
                patients[pid]["condition"]
                for pid in split_ids
            )

            print(f"\n  {split_name.upper()} class counts:")

            for condition in CLASS_TO_LABEL:
                print(
                    f"    {condition:<32} "
                    f"{class_counts[condition]:>4}"
                )

    # Save patient-level split assignments.
    split_file = OUTPUT_ROOT / "patient_fold_assignments.csv"

    with split_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "fold",
            "patient_id",
            "condition",
            "label",
            "split",
        ])

        for fold_number in range(1, NUMBER_OF_FOLDS + 1):
            for pid in patient_ids:
                writer.writerow([
                    fold_number,
                    pid,
                    patients[pid]["condition"],
                    patients[pid]["label"],
                    fold_assignments[(fold_number, pid)],
                ])

    print(f"\nSaved patient fold assignments: {split_file}")

    return fold_definitions


# ============================================================
# 6. COUNT WINDOWS AND ALLOCATE STORAGE
# ============================================================

def calculate_total_windows(recordings):
    return sum(
        record["number_of_windows"]
        for record in recordings
    )


# ============================================================
# 7. READ AND VALIDATE SENSOR RECORDINGS
# ============================================================

def load_sensor_recording(record):
    path = record["recording_path"]

    try:
        data = np.loadtxt(
            path,
            delimiter=",",
            dtype=np.float32,
            ndmin=2,
        )
    except Exception as error:
        raise RuntimeError(
            f"Unable to load recording: {path}\n{error}"
        )

    if data.ndim != 2 or data.shape[1] != EXPECTED_COLUMNS:
        raise ValueError(
            f"Invalid recording shape {data.shape}: {path}"
        )

    if data.shape[0] != record["declared_rows"]:
        raise ValueError(
            f"Row mismatch for {path}: "
            f"declared={record['declared_rows']}, "
            f"actual={data.shape[0]}"
        )

    if not np.isfinite(data).all():
        raise ValueError(
            f"Non-finite sensor values: {path}"
        )

    timestamps = data[:, 0].astype(np.float64)

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(
            f"Non-increasing timestamps: {path}"
        )

    # Timestamp is column 0.
    # The six IMU channels are columns 1 to 6.
    signal = data[:, 1:7]

    return signal


# ============================================================
# 8. EXTRACT WINDOWS
# ============================================================

def prepare_windows(recordings):
    section("STEP 4 - EXTRACTING SENSOR WINDOWS")

    total_windows = calculate_total_windows(recordings)

    expected_shape = (
        total_windows,
        WINDOW_SIZE,
        len(CHANNEL_NAMES),
    )

    required_bytes = (
        total_windows
        * WINDOW_SIZE
        * len(CHANNEL_NAMES)
        * np.dtype(np.float32).itemsize
    )

    print(f"Total expected windows: {total_windows:,}")
    print(f"Sequence shape: {expected_shape}")
    print(
        f"Approximate raw array size: "
        f"{required_bytes / (1024 ** 3):.2f} GB"
    )

    x_path = OUTPUT_ROOT / "X_raw.npy"

    if x_path.exists():
        raise FileExistsError(
            f"{x_path} already exists. "
            "Move or rename the old output before rerunning."
        )

    X = np.lib.format.open_memmap(
        x_path,
        mode="w+",
        dtype=np.float32,
        shape=expected_shape,
    )

    metadata_path = OUTPUT_ROOT / "sequence_metadata.csv"

    metadata_fields = [
        "sample_index",
        "patient_id",
        "condition",
        "label",
        "age",
        "gender",
        "handedness",
        "task",
        "wrist",
        "window_index",
        "start_row",
        "end_row",
        "source_file",
    ]

    cursor = 0

    try:
        with metadata_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as metadata_file:

            writer = csv.DictWriter(
                metadata_file,
                fieldnames=metadata_fields,
            )

            writer.writeheader()

            for recording_number, record in enumerate(
                recordings,
                start=1,
            ):
                signal = load_sensor_recording(record)

                # sliding_window_view returns:
                # (number_of_possible_windows, 6, 512)
                views = np.lib.stride_tricks.sliding_window_view(
                    signal,
                    window_shape=WINDOW_SIZE,
                    axis=0,
                )

                # Select every STRIDE samples and transpose
                # to the model shape: (windows, 512, 6)
                windows = views[::STRIDE].transpose(0, 2, 1)

                windows = np.ascontiguousarray(
                    windows,
                    dtype=np.float32,
                )

                number_of_windows = windows.shape[0]

                if number_of_windows != record["number_of_windows"]:
                    raise RuntimeError(
                        f"Window count mismatch: "
                        f"{record['source_file']}"
                    )

                end_cursor = cursor + number_of_windows

                X[cursor:end_cursor] = windows

                for window_index in range(number_of_windows):
                    start_row = window_index * STRIDE

                    end_row = start_row + WINDOW_SIZE

                    writer.writerow({
                        "sample_index": cursor + window_index,
                        "patient_id": record["patient_id"],
                        "condition": record["condition"],
                        "label": record["label"],
                        "age": record["age"],
                        "gender": record["gender"],
                        "handedness": record["handedness"],
                        "task": record["task"],
                        "wrist": record["wrist"],
                        "window_index": window_index,
                        "start_row": start_row,
                        "end_row": end_row,
                        "source_file": record["source_file"],
                    })

                cursor = end_cursor

                if (
                    recording_number % 500 == 0
                    or recording_number == len(recordings)
                ):
                    print(
                        f"Processed recordings: "
                        f"{recording_number}/{len(recordings)} | "
                        f"Windows: {cursor:,}/{total_windows:,}"
                    )

        X.flush()

    except Exception:
        del X

        # An incomplete output must not be used for training.
        if x_path.exists():
            x_path.unlink()

        raise

    if cursor != total_windows:
        del X

        raise RuntimeError(
            f"Final window count mismatch: "
            f"expected={total_windows}, actual={cursor}"
        )

    del X

    print(f"\nSaved sequences: {x_path}")
    print(f"Saved metadata:  {metadata_path}")

    return x_path, metadata_path, total_windows


# ============================================================
# 9. LOAD SEQUENCE METADATA
# ============================================================

def load_sequence_metadata(path):
    metadata = []

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            row["sample_index"] = int(row["sample_index"])
            row["label"] = int(row["label"])

            metadata.append(row)

    return metadata


# ============================================================
# 10. CALCULATE TRAINING-ONLY NORMALIZATION
# ============================================================

def calculate_normalization(X, train_indices):
    """
    Calculates per-channel mean and standard deviation.

    Only training sequences are used.

    All time points in the training windows contribute
    to the statistics.
    """

    channel_sum = np.zeros(
        len(CHANNEL_NAMES),
        dtype=np.float64,
    )

    channel_squared_sum = np.zeros(
        len(CHANNEL_NAMES),
        dtype=np.float64,
    )

    total_values = 0

    batch_size = 256

    for start in range(0, len(train_indices), batch_size):
        batch_indices = train_indices[
            start:start + batch_size
        ]

        batch = np.asarray(
            X[batch_indices],
            dtype=np.float64,
        )

        channel_sum += batch.sum(axis=(0, 1))

        channel_squared_sum += np.square(batch).sum(
            axis=(0, 1)
        )

        total_values += batch.shape[0] * batch.shape[1]

    if total_values == 0:
        raise ValueError("No training sequences available.")

    mean = channel_sum / total_values

    variance = (
        channel_squared_sum / total_values
    ) - np.square(mean)

    variance = np.maximum(variance, 0.0)

    std = np.sqrt(variance)

    # Prevent division by zero.
    std = np.where(std < 1e-8, 1.0, std)

    return mean, std


# ============================================================
# 11. GENERATE FOLD INDICES AND NORMALIZATION FILES
# ============================================================

def prepare_fold_artifacts(
    x_path,
    metadata_path,
    fold_definitions,
):
    section("STEP 5 - CREATING FOLD DATASETS")

    X = np.load(
        x_path,
        mmap_mode="r",
    )

    metadata = load_sequence_metadata(metadata_path)

    if len(metadata) != X.shape[0]:
        raise RuntimeError(
            "Sequence metadata count does not match X_raw.npy"
        )

    patient_ids = np.array([
        row["patient_id"]
        for row in metadata
    ])

    labels = np.array([
        row["label"]
        for row in metadata
    ])

    all_indices = np.arange(len(metadata))

    for fold_number, splits in fold_definitions.items():
        fold_dir = FOLDS_DIR / f"fold_{fold_number}"

        fold_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        train_mask = np.isin(
            patient_ids,
            list(splits["train"]),
        )

        val_mask = np.isin(
            patient_ids,
            list(splits["validation"]),
        )

        test_mask = np.isin(
            patient_ids,
            list(splits["test"]),
        )

        train_indices = all_indices[train_mask]
        val_indices = all_indices[val_mask]
        test_indices = all_indices[test_mask]

        # Verify no participant leakage at sequence level.
        train_patients = set(patient_ids[train_indices])
        val_patients = set(patient_ids[val_indices])
        test_patients = set(patient_ids[test_indices])

        assert train_patients.isdisjoint(val_patients)
        assert train_patients.isdisjoint(test_patients)
        assert val_patients.isdisjoint(test_patients)

        np.save(
            fold_dir / "train_indices.npy",
            train_indices,
        )

        np.save(
            fold_dir / "validation_indices.npy",
            val_indices,
        )

        np.save(
            fold_dir / "test_indices.npy",
            test_indices,
        )

        # Statistics use training windows only.
        mean, std = calculate_normalization(
            X,
            train_indices,
        )

        normalization_data = {
            "fold": fold_number,
            "channels": CHANNEL_NAMES,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "method": "training_fold_global_per_channel_z_score",
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "sampling_rate_metadata_hz": EXPECTED_SAMPLING_RATE,
            "statistics_source": "training_sequences_only",
        }

        normalization_path = (
            NORMALIZATION_DIR
            / f"fold_{fold_number}_statistics.json"
        )

        with normalization_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                normalization_data,
                file,
                indent=4,
            )

        print(f"\nFold {fold_number}")
        print(f"  Train sequences:      {len(train_indices):,}")
        print(f"  Validation sequences: {len(val_indices):,}")
        print(f"  Test sequences:       {len(test_indices):,}")

        print("\n  Test class counts:")

        test_counts = Counter(
            labels[test_indices]
        )

        for label in range(len(CLASS_TO_LABEL)):
            print(
                f"    {LABEL_TO_CLASS[label]:<32}"
                f"{test_counts[label]:>6}"
            )

        print(
            f"\n  Normalization statistics: "
            f"{normalization_path.name}"
        )

        print(
            f"  Mean: {np.round(mean, 6).tolist()}"
        )

        print(
            f"  Std:  {np.round(std, 6).tolist()}"
        )

    del X

    print("\nAll fold artifacts created successfully.")


# ============================================================
# 12. SAVE DATASET SUMMARY
# ============================================================

def save_dataset_summary(
    patients,
    recordings,
    total_windows,
):
    summary = {
        "dataset": "PADS",
        "participants": len(patients),
        "recordings": len(recordings),
        "classes": CLASS_TO_LABEL,
        "number_of_classes": len(CLASS_TO_LABEL),
        "channel_names": CHANNEL_NAMES,
        "number_of_channels": len(CHANNEL_NAMES),
        "window_size": WINDOW_SIZE,
        "overlap": WINDOW_OVERLAP,
        "stride": STRIDE,
        "estimated_window_duration_seconds": (
            WINDOW_SIZE / EXPECTED_SAMPLING_RATE
        ),
        "expected_sampling_rate_hz": EXPECTED_SAMPLING_RATE,
        "number_of_folds": NUMBER_OF_FOLDS,
        "random_state": RANDOM_STATE,
        "total_sequences": total_windows,
        "wrist_strategy": (
            "Both wrists retained as separate recordings; "
            "all recordings from each participant stay in "
            "the same fold."
        ),
        "normalization": (
            "Per-channel mean and standard deviation "
            "calculated using training sequences only "
            "for each fold."
        ),
        "windowing": (
            "Independent windows within each recording; "
            "windows do not cross recording boundaries."
        ),
    }

    summary_path = OUTPUT_ROOT / "dataset_summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print(f"\nDataset summary saved: {summary_path}")


# ============================================================
# 13. MAIN
# ============================================================

def main():
    section("NEUROSCREEN MULTICLASS PREPROCESSING")

    print("Project root:", PROJECT_ROOT)
    print("Dataset root:", DATASET_ROOT)
    print("Output root:", OUTPUT_ROOT)

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"PADS dataset not found: {DATASET_ROOT}"
        )

    if not PATIENT_DIR.exists():
        raise FileNotFoundError(PATIENT_DIR)

    if not MOVEMENT_DIR.exists():
        raise FileNotFoundError(MOVEMENT_DIR)

    x_path = OUTPUT_ROOT / "X_raw.npy"

    if x_path.exists():
        raise FileExistsError(
            f"\nExisting output found: {x_path}\n"
            "Do not overwrite existing datasets accidentally.\n"
            "Rename or back up the output folder before rerunning."
        )

    ensure_directories()

    patients = load_patients()

    recordings = discover_recordings(patients)

    if not recordings:
        raise RuntimeError("No valid recordings discovered.")

    fold_definitions = create_patient_folds(patients)

    x_path, metadata_path, total_windows = prepare_windows(
        recordings
    )

    prepare_fold_artifacts(
        x_path,
        metadata_path,
        fold_definitions,
    )

    save_dataset_summary(
        patients,
        recordings,
        total_windows,
    )

    section("PREPROCESSING COMPLETED")

    print("Participants:", len(patients))
    print("Recordings:", len(recordings))
    print("Sequences:", f"{total_windows:,}")
    print("Classes:", len(CLASS_TO_LABEL))
    print("Folds:", NUMBER_OF_FOLDS)

    print("\nOutput directory:")
    print(OUTPUT_ROOT)

    print("\nIMPORTANT:")
    print("- X_raw.npy contains unnormalized sequences.")
    print("- Use each fold's statistics for normalization.")
    print("- Use only that fold's train/validation/test indices.")
    print("- Never use test sequences during training.")
    print("- This script does not train a neural network.")

    print("\nNeuroScreen preprocessing finished successfully.")


if __name__ == "__main__":
    main()
