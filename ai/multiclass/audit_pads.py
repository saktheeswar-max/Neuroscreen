
"""
NeuroScreen - PADS Multiclass Dataset Audit
--------------------------------------------
Purpose:
1. Inspect patient metadata and diagnosis labels.
2. Count patients by condition.
3. Inspect movement observation metadata.
4. Inspect available recording files.
5. Check existing binary split metadata.
6. Report missing or unreadable JSON files.

READ-ONLY: Does not modify the dataset or existing models.
"""

import json
import csv
from pathlib import Path
from collections import Counter, defaultdict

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

EXISTING_METADATA = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "processed"
    / "pads"
    / "patient_metadata.csv"
)

CONDITION_KEYS = {
    "condition",
    "diagnosis",
    "disease",
    "patient_condition",
    "clinical_condition",
    "group",
    "label",
    "class",
    "diagnostic_group",
}

ID_KEYS = {
    "patient_id",
    "subject_id",
    "participant_id",
    "patient",
    "subject",
    "participant",
}


def read_json(path):
    """Read JSON safely."""
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        print(f"[WARNING] Could not read {path.name}: {error}")
        return None


def find_values(data, target_keys):
    """Recursively find values associated with selected keys."""
    results = []

    if isinstance(data, dict):
        for key, value in data.items():
            normalized_key = str(key).lower().replace("-", "_")

            if normalized_key in target_keys:
                if isinstance(value, (str, int, float)):
                    results.append(str(value))

            results.extend(find_values(value, target_keys))

    elif isinstance(data, list):
        for item in data:
            results.extend(find_values(item, target_keys))

    return results


def show_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def audit_patient_metadata():
    show_section("1. PATIENT METADATA AUDIT")

    if not PATIENT_DIR.exists():
        print(f"[ERROR] Patient directory not found: {PATIENT_DIR}")
        return

    patient_files = sorted(PATIENT_DIR.glob("patient_*.json"))

    print(f"Patient JSON files found: {len(patient_files)}")

    condition_counts = Counter()
    missing_condition = []
    unreadable_files = []
    patient_details = []

    for path in patient_files:
        data = read_json(path)

        if data is None:
            unreadable_files.append(path.name)
            continue

        conditions = find_values(data, CONDITION_KEYS)
        patient_ids = find_values(data, ID_KEYS)

        # Preserve the actual metadata values for inspection.
        condition = conditions[0] if conditions else "UNKNOWN"
        patient_id = patient_ids[0] if patient_ids else path.stem

        condition_counts[condition] += 1

        if not conditions:
            missing_condition.append(path.name)

        patient_details.append({
            "patient_id": patient_id,
            "condition": condition,
            "file": path.name,
        })

    print("\nPATIENT COUNTS BY CONDITION")

    for condition, count in condition_counts.most_common():
        print(f"{condition:<40} {count:>5}")

    print(f"\nTotal readable patient records: {len(patient_details)}")
    print(f"Missing condition metadata: {len(missing_condition)}")
    print(f"Unreadable patient files: {len(unreadable_files)}")

    if missing_condition:
        print("\nExamples without condition metadata:")
        for name in missing_condition[:10]:
            print(" -", name)

    return patient_details


def audit_movement_observations(patient_details):
    show_section("2. MOVEMENT OBSERVATION AUDIT")

    if not MOVEMENT_DIR.exists():
        print(f"[ERROR] Movement directory not found: {MOVEMENT_DIR}")
        return

    observation_files = sorted(
        MOVEMENT_DIR.glob("observation_*.json")
    )

    print(f"Observation JSON files found: {len(observation_files)}")

    observation_conditions = Counter()
    missing_condition = []
    unreadable_files = []

    for path in observation_files:
        data = read_json(path)

        if data is None:
            unreadable_files.append(path.name)
            continue

        conditions = find_values(data, CONDITION_KEYS)
        condition = conditions[0] if conditions else "UNKNOWN"

        observation_conditions[condition] += 1

        if not conditions:
            missing_condition.append(path.name)

    print("\nOBSERVATION COUNTS BY CONDITION")

    for condition, count in observation_conditions.most_common():
        print(f"{condition:<40} {count:>5}")

    print(f"\nReadable observations: {sum(observation_conditions.values())}")
    print(f"Observations without condition metadata: {len(missing_condition)}")
    print(f"Unreadable observation files: {len(unreadable_files)}")

    if missing_condition:
        print("\nExamples without condition metadata:")
        for name in missing_condition[:10]:
            print(" -", name)


def audit_recording_files():
    show_section("3. RECORDING FILE AUDIT")

    if not DATASET_ROOT.exists():
        print("[ERROR] Dataset root does not exist.")
        return

    extensions = Counter()
    directory_counts = Counter()
    recording_extensions = {".txt", ".csv", ".tsv", ".parquet"}

    for path in DATASET_ROOT.rglob("*"):
        if path.is_file():
            extensions[path.suffix.lower() or "[no extension]"] += 1
            directory_counts[path.parent.relative_to(DATASET_ROOT).as_posix()] += 1

    print("FILE COUNTS BY EXTENSION")

    for extension, count in extensions.most_common():
        print(f"{extension:<20} {count:>8}")

    recording_count = sum(
        count for extension, count in extensions.items()
        if extension in recording_extensions
    )

    print(f"\nPotential recording files: {recording_count}")

    print("\nTOP DATASET DIRECTORIES")

    for directory, count in directory_counts.most_common(20):
        print(f"{directory:<50} {count:>6}")

    print("\nEXAMPLE RECORDING FILES")

    examples = [
        path for path in DATASET_ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in recording_extensions
    ]

    for path in examples[:15]:
        print(path.relative_to(DATASET_ROOT))


def audit_existing_binary_metadata():
    show_section("4. EXISTING BINARY SPLIT METADATA")

    if not EXISTING_METADATA.exists():
        print("Existing patient_metadata.csv was not found.")
        print(EXISTING_METADATA)
        return

    try:
        with EXISTING_METADATA.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.DictReader(file)

            print("CSV columns:")
            print(reader.fieldnames)

            rows = list(reader)

        print(f"\nTotal metadata rows: {len(rows)}")

        if not rows:
            return

        for column in ["condition", "label", "split"]:
            if column in (reader.fieldnames or []):
                counts = Counter(
                    row.get(column, "UNKNOWN") for row in rows
                )

                print(f"\nCounts by {column}:")

                for value, count in counts.most_common():
                    print(f"  {value:<35} {count:>6}")

    except Exception as error:
        print(f"[ERROR] Could not inspect metadata: {error}")


def main():
    show_section("NEUROSCREEN - PADS MULTICLASS DATASET AUDIT")

    print("Project root:", PROJECT_ROOT)
    print("Dataset root:", DATASET_ROOT)

    if not DATASET_ROOT.exists():
        print("\n[ERROR] Dataset path does not exist.")
        return

    print("\nDataset directory exists: YES")

    patient_details = audit_patient_metadata()

    audit_movement_observations(patient_details)

    audit_recording_files()

    audit_existing_binary_metadata()

    show_section("5. AUDIT COMPLETED")

    print("No dataset files were modified.")
    print("No models were trained.")
    print("\nPlease share the complete terminal output.")


if __name__ == "__main__":
    main()
