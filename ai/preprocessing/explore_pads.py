"""
NeuroScreen - PADS Dataset Explorer

This script inspects the PADS Parkinson's Disease Smartwatch dataset
and produces a summary of:

- Participants and their conditions
- Movement observations
- Available assessment tasks
- Wrist recordings
- Sensor channels
- Sampling rates
- Missing referenced time-series files
- Available time-series TXT files

IMPORTANT:
This script only explores the dataset.
It does NOT modify the original PADS files.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PADS_ROOT = (
    PROJECT_ROOT
    / "data"
    / "pads"
    / "raw"
    / "pads-parkinsons-disease-smartwatch-dataset-1.0.0"
)

PATIENTS_DIR = PADS_ROOT / "patients"
MOVEMENT_DIR = PADS_ROOT / "movement"
TIMESERIES_DIR = MOVEMENT_DIR / "timeseries"


# ============================================================
# Helper Functions
# ============================================================

def load_json(file_path: Path) -> dict:
    """Load a JSON file and return it as a dictionary."""

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def print_section(title: str) -> None:
    """Print a formatted section heading."""

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# Dataset Validation
# ============================================================

def validate_dataset() -> None:
    """Check that the expected PADS directories exist."""

    print_section("DATASET VALIDATION")

    required_paths = [
        PADS_ROOT,
        PATIENTS_DIR,
        MOVEMENT_DIR,
        TIMESERIES_DIR,
    ]

    for path in required_paths:
        status = "OK" if path.exists() else "MISSING"
        print(f"{status:>8} : {path}")


# ============================================================
# Patient Analysis
# ============================================================

def analyze_patients() -> None:
    """Analyze participant condition information."""

    print_section("PATIENT / PARTICIPANT ANALYSIS")

    patient_files = sorted(
        PATIENTS_DIR.glob("patient_*.json")
    )

    print(f"Patient files found: {len(patient_files)}")

    conditions = Counter()
    ages = []

    for patient_file in patient_files:

        try:
            patient = load_json(patient_file)

            condition = patient.get(
                "condition",
                "Unknown",
            )

            conditions[condition] += 1

            age = patient.get("age")

            if isinstance(age, (int, float)):
                ages.append(age)

        except Exception as exc:

            print(
                f"WARNING: Could not read "
                f"{patient_file.name}: {exc}"
            )

    print("\nConditions:")

    for condition, count in conditions.most_common():

        print(
            f"  {condition}: {count}"
        )

    if ages:

        average_age = sum(ages) / len(ages)

        print("\nAge statistics:")

        print(
            f"  Participants with age: {len(ages)}"
        )

        print(
            f"  Minimum age: {min(ages):.1f}"
        )

        print(
            f"  Maximum age: {max(ages):.1f}"
        )

        print(
            f"  Average age: {average_age:.2f}"
        )


# ============================================================
# Movement Observation Analysis
# ============================================================

def analyze_movement_observations() -> None:
    """Analyze movement observation metadata."""

    print_section("MOVEMENT OBSERVATION ANALYSIS")

    observation_files = sorted(
        MOVEMENT_DIR.glob("observation_*.json")
    )

    print(
        f"Movement observation files found: "
        f"{len(observation_files)}"
    )

    tasks = Counter()
    wrists = Counter()
    sampling_rates = Counter()
    channels = Counter()

    referenced_files = []

    for observation_file in observation_files:

        try:
            observation = load_json(observation_file)

            # ------------------------------------------------
            # Sampling rate
            # ------------------------------------------------

            sampling_rate = observation.get(
                "sampling_rate",
                "Unknown",
            )

            sampling_rates[sampling_rate] += 1

            # ------------------------------------------------
            # Sessions / tasks
            # ------------------------------------------------

            for session in observation.get(
                "session",
                []
            ):

                task_name = session.get(
                    "record_name",
                    "Unknown",
                )

                tasks[task_name] += 1

                # --------------------------------------------
                # Sensor records
                # --------------------------------------------

                for record in session.get(
                    "records",
                    []
                ):

                    wrist = record.get(
                        "device_location",
                        "Unknown",
                    )

                    wrists[wrist] += 1

                    # ----------------------------------------
                    # Sensor channels
                    # ----------------------------------------

                    for channel in record.get(
                        "channels",
                        []
                    ):

                        channels[channel] += 1

                    # ----------------------------------------
                    # Referenced time-series file
                    # ----------------------------------------

                    file_name = record.get(
                        "file_name"
                    )

                    if file_name:
                        referenced_files.append(
                            file_name
                        )

        except Exception as exc:

            print(
                f"WARNING: Could not read "
                f"{observation_file.name}: {exc}"
            )

    # ========================================================
    # Display tasks
    # ========================================================

    print("\nAssessment tasks:")

    for task, count in tasks.most_common():

        print(
            f"  {task}: {count}"
        )

    # ========================================================
    # Display wrists
    # ========================================================

    print("\nWrist/device locations:")

    for wrist, count in wrists.most_common():

        print(
            f"  {wrist}: {count}"
        )

    # ========================================================
    # Display sampling rates
    # ========================================================

    print("\nSampling rates:")

    for rate, count in sampling_rates.most_common():

        print(
            f"  {rate} Hz: {count} observations"
        )

    # ========================================================
    # Display sensor channels
    # ========================================================

    print("\nSensor channels:")

    for channel, count in channels.most_common():

        print(
            f"  {channel}: {count}"
        )

    # ========================================================
    # Referenced files
    # ========================================================

    print(
        f"\nReferenced time-series files: "
        f"{len(referenced_files)}"
    )

    # ========================================================
    # Verify referenced time-series files
    #
    # IMPORTANT:
    # The observation JSON stores paths such as:
    #
    # timeseries/001_Relaxed_LeftWrist.txt
    #
    # Therefore we need to resolve the path relative to
    # MOVEMENT_DIR rather than TIMESERIES_DIR.
    # ========================================================

    missing_files = []

    for relative_file in referenced_files:

        relative_path = Path(relative_file)

        # ----------------------------------------------------
        # If the reference starts with "timeseries/",
        # resolve it from the movement directory.
        # ----------------------------------------------------

        if (
            relative_path.parts
            and relative_path.parts[0].lower()
            == "timeseries"
        ):

            file_path = MOVEMENT_DIR / relative_path

        else:

            file_path = TIMESERIES_DIR / relative_path

        if not file_path.exists():

            missing_files.append(
                relative_file
            )

    # ========================================================
    # Missing file result
    # ========================================================

    print(
        f"Missing referenced time-series files: "
        f"{len(missing_files)}"
    )

    if missing_files:

        print("\nFirst missing files:")

        for missing in missing_files[:10]:

            print(
                f"  {missing}"
            )

    else:

        print(
            "\nAll referenced time-series files "
            "were found successfully."
        )


# ============================================================
# Time-Series File Analysis
# ============================================================

def analyze_timeseries_files() -> None:
    """Analyze the number of raw sensor time-series files."""

    print_section("TIME-SERIES FILE ANALYSIS")

    if not TIMESERIES_DIR.exists():

        print(
            "Time-series directory does not exist."
        )

        return

    files = list(
        TIMESERIES_DIR.glob("*.txt")
    )

    print(
        f"Time-series TXT files found: "
        f"{len(files)}"
    )

    if files:

        print("\nExample files:")

        for file_path in files[:10]:

            print(
                f"  {file_path.name}"
            )


# ============================================================
# Main
# ============================================================

def main() -> None:
    """Run the complete PADS exploration."""

    print()

    print(
        "NeuroScreen - PADS Dataset Explorer"
    )

    print(
        f"Dataset path: {PADS_ROOT}"
    )

    # --------------------------------------------------------
    # Run all analysis functions
    # --------------------------------------------------------

    validate_dataset()

    analyze_patients()

    analyze_movement_observations()

    analyze_timeseries_files()

    # --------------------------------------------------------
    # Completion message
    # --------------------------------------------------------

    print_section(
        "EXPLORATION COMPLETE"
    )

    print(
        "The original PADS dataset was only "
        "read and analyzed."
    )

    print(
        "No original dataset files were modified."
    )


# ============================================================
# Program Entry Point
# ============================================================

if __name__ == "__main__":
    main()