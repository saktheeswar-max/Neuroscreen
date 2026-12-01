
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "ai" / "datasets" / "multiclass" / "pads"

X_PATH = DATA / "X_raw.npy"
META_PATH = DATA / "sequence_metadata.csv"
ASSIGN_PATH = DATA / "patient_fold_assignments.csv"

LABELS = {
    0: "Healthy",
    1: "Parkinson's",
    2: "Essential Tremor",
    3: "Atypical Parkinsonism",
    4: "Multiple Sclerosis",
    5: "Other Movement Disorders",
}


def main():
    print("=" * 70)
    print("NEUROSCREEN MULTICLASS DATASET VERIFICATION")
    print("=" * 70)

    for path in [X_PATH, META_PATH, ASSIGN_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    X = np.load(X_PATH, mmap_mode="r")

    print("\n1. ARRAY VALIDATION")
    print("Shape:", X.shape)
    print("Data type:", X.dtype)

    assert X.ndim == 3
    assert X.shape[1:] == (512, 6)
    assert X.dtype == np.float32

    # Check finite values in batches without loading
    # the entire array into RAM.
    for start in range(0, len(X), 512):
        batch = np.asarray(X[start:start + 512])
        assert np.isfinite(batch).all(), (
            f"Invalid values near sequence {start}"
        )

    print("Finite-value check: PASSED")

    print("\n2. SEQUENCE METADATA VALIDATION")

    with META_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as f:
        metadata = list(csv.DictReader(f))

    assert len(metadata) == len(X)

    assert [
        int(row["sample_index"]) for row in metadata
    ] == list(range(len(X)))

    labels = Counter(
        int(row["label"]) for row in metadata
    )

    for label, name in LABELS.items():
        print(f"{name:<32}: {labels[label]:>7,}")
        assert labels[label] > 0

    print("Metadata alignment: PASSED")

    print("\n3. PATIENT FOLD ASSIGNMENT VALIDATION")

    with ASSIGN_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as f:
        assignments = list(csv.DictReader(f))

    assignment_map = {}

    for row in assignments:
        key = (int(row["fold"]), row["patient_id"])
        assignment_map[key] = row["split"]

    patient_ids = {
        row["patient_id"] for row in metadata
    }

    for fold in range(1, 6):
        split_sets = {}

        for split in ["train", "validation", "test"]:
            split_sets[split] = {
                pid
                for pid in patient_ids
                if assignment_map.get((fold, pid)) == split
            }

        train = split_sets["train"]
        val = split_sets["validation"]
        test = split_sets["test"]

        assert train.isdisjoint(val)
        assert train.isdisjoint(test)
        assert val.isdisjoint(test)

        assert train | val | test == patient_ids

        print(
            f"Fold {fold}: "
            f"train={len(train)}, "
            f"validation={len(val)}, "
            f"test={len(test)}"
        )

    print("Patient-level separation: PASSED")

    print("\n4. SEQUENCE-TO-PATIENT SPLIT VALIDATION")

    for fold in range(1, 6):
        folder = DATA / "folds" / f"fold_{fold}"

        indices = {}

        for split in ["train", "validation", "test"]:
            indices[split] = np.load(
                folder / f"{split}_indices.npy"
            )

            assert len(indices[split]) > 0

        index_sets = {
            name: set(values.tolist())
            for name, values in indices.items()
        }

        assert index_sets["train"].isdisjoint(
            index_sets["validation"]
        )

        assert index_sets["train"].isdisjoint(
            index_sets["test"]
        )

        assert index_sets["validation"].isdisjoint(
            index_sets["test"]
        )

        assert len(set.union(*index_sets.values())) == len(X)

        for split, sequence_indices in indices.items():
            split_patients = {
                metadata[int(index)]["patient_id"]
                for index in sequence_indices
            }

            expected_patients = {
                pid
                for pid in patient_ids
                if assignment_map[(fold, pid)] == split
            }

            assert split_patients == expected_patients

        stats_path = (
            DATA / "normalization"
            / f"fold_{fold}_statistics.json"
        )

        with stats_path.open("r", encoding="utf-8") as f:
            stats = json.load(f)

        assert stats["statistics_source"] == (
            "training_sequences_only"
        )

        assert len(stats["mean"]) == 6
        assert len(stats["std"]) == 6
        assert all(value > 0 for value in stats["std"])

        print(f"Fold {fold}: indices and normalization PASSED")

    print("\n5. WRIST AND TASK VALIDATION")

    wrist_counts = Counter(
        row["wrist"] for row in metadata
    )

    for wrist, count in wrist_counts.items():
        print(f"{wrist}: {count:,} sequences")

    assert set(wrist_counts) == {
        "LeftWrist", "RightWrist"
    }

    print("Tasks:", len(set(row["task"] for row in metadata)))

    print("\n" + "=" * 70)
    print("ALL DATASET VERIFICATION CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
