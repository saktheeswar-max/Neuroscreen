
"""
NeuroScreen - PADS Recording Integrity Audit
---------------------------------------------
Checks:
- Patient-to-observation mapping
- Diagnosis labels
- Session/task and wrist metadata
- Recording file existence
- Actual rows versus declared rows
- Seven-column numeric sensor structure
- Missing/non-finite values
- Timestamp ordering and sampling intervals

READ-ONLY: No dataset files are modified.
"""

import json
import math
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "data" / "pads" / "raw"
    / "pads-parkinsons-disease-smartwatch-dataset-1.0.0"
)

PATIENT_DIR = DATASET / "patients"
MOVEMENT_DIR = DATASET / "movement"

EXPECTED_CHANNELS = 7
EXPECTED_WRISTS = {"LeftWrist", "RightWrist"}

def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def main():
    print("=" * 75)
    print("NEUROSCREEN - PADS RECORDING INTEGRITY AUDIT")
    print("=" * 75)

    # --------------------------------------------------
    # 1. Load patient labels
    # --------------------------------------------------
    patients = {}

    for path in PATIENT_DIR.glob("patient_*.json"):
        try:
            data = read_json(path)
            patient_id = str(data["id"]).zfill(3)
            condition = data.get("condition", "UNKNOWN")

            patients[patient_id] = condition
        except Exception as exc:
            print(f"[PATIENT ERROR] {path.name}: {exc}")

    print(f"\nPatients loaded: {len(patients)}")

    print("\nPatient counts by diagnosis:")
    for condition, count in Counter(
        patients.values()
    ).most_common():
        print(f"  {condition:<35} {count:>5}")

    # --------------------------------------------------
    # 2. Audit observation mappings and recordings
    # --------------------------------------------------
    observations = sorted(
        (DATASET / "movement").glob("observation_*.json")
    )

    print(f"\nObservation files found: {len(observations)}")

    summary = defaultdict(Counter)
    task_counts = defaultdict(Counter)
    wrist_counts = defaultdict(Counter)

    errors = []
    missing_observations = []
    seen_subjects = set()
    recording_total = 0
    total_rows = 0
    total_bytes = 0

    row_mismatches = 0
    column_errors = 0
    non_numeric_rows = 0
    non_finite_rows = 0
    timestamp_errors = 0

    sampling_intervals = []
    examples = []

    for observation_path in observations:
        try:
            observation = read_json(observation_path)
        except Exception as exc:
            errors.append(
                f"Unreadable observation {observation_path.name}: {exc}"
            )
            continue

        subject_id = str(
            observation.get("subject_id", "")
        ).zfill(3)

        if not subject_id or subject_id == "000":
            errors.append(
                f"Missing subject_id: {observation_path.name}"
            )
            continue

        seen_subjects.add(subject_id)

        if subject_id not in patients:
            errors.append(
                f"No patient metadata for subject {subject_id}"
            )
            condition = "UNMATCHED"
        else:
            condition = patients[subject_id]

        sampling_rate = observation.get("sampling_rate")

        if not isinstance(sampling_rate, (int, float)):
            errors.append(
                f"Invalid sampling rate for subject {subject_id}"
            )

        sessions = observation.get("session", [])

        if not isinstance(sessions, list):
            errors.append(
                f"Invalid session list for subject {subject_id}"
            )
            continue

        for session in sessions:
            task = session.get("record_name", "UNKNOWN")
            declared_rows = session.get("rows")

            records = session.get("records", [])

            for record in records:
                recording_total += 1

                wrist = record.get(
                    "device_location", "UNKNOWN"
                )

                filename = record.get("file_name", "")

                summary[condition]["recordings"] += 1
                task_counts[condition][task] += 1
                wrist_counts[condition][wrist] += 1

                if wrist not in EXPECTED_WRISTS:
                    errors.append(
                        f"Unexpected wrist: {subject_id}, {wrist}"
                    )

                channels = record.get("channels", [])

                if len(channels) != EXPECTED_CHANNELS:
                    errors.append(
                        f"Unexpected channel metadata: "
                        f"{subject_id}, {task}, {wrist}"
                    )

                if len(channels) == EXPECTED_CHANNELS:
                    expected_names = [
                        "Time",
                        "Accelerometer_X",
                        "Accelerometer_Y",
                        "Accelerometer_Z",
                        "Gyroscope_X",
                        "Gyroscope_Y",
                        "Gyroscope_Z",
                    ]

                    if channels != expected_names:
                        errors.append(
                            f"Unexpected channel order: "
                            f"{subject_id}, {task}, {wrist}"
                        )

                if not filename:
                    errors.append(
                        f"Missing filename: {subject_id}, {task}"
                    )
                    continue

                # file_name is relative to the movement directory
                recording_path = MOVEMENT_DIR / filename

                if not recording_path.is_file():
                    errors.append(
                        f"Missing recording: {filename}"
                    )
                    summary[condition]["missing_files"] += 1
                    continue

                summary[condition]["existing_files"] += 1

                actual_rows = 0
                previous_time = None
                local_bad_columns = False
                local_non_numeric = False
                local_non_finite = False
                local_timestamp_error = False

                # Validate every row without loading the entire file
                with recording_path.open(
                    "r", encoding="utf-8"
                ) as f:
                    for line_number, line in enumerate(f, 1):
                        line = line.strip()

                        if not line:
                            continue

                        actual_rows += 1
                        values = line.split(",")

                        if len(values) != EXPECTED_CHANNELS:
                            local_bad_columns = True
                            continue

                        try:
                            numbers = [float(v) for v in values]
                        except ValueError:
                            local_non_numeric = True
                            continue

                        if not all(math.isfinite(v) for v in numbers):
                            local_non_finite = True
                            continue

                        timestamp = numbers[0]

                        if previous_time is not None:
                            interval = timestamp - previous_time

                            if interval <= 0:
                                local_timestamp_error = True
                            elif len(sampling_intervals) < 50000:
                                sampling_intervals.append(interval)

                        previous_time = timestamp

                total_rows += actual_rows
                total_bytes += recording_path.stat().st_size

                if isinstance(declared_rows, int):
                    if actual_rows != declared_rows:
                        row_mismatches += 1
                        summary[condition]["row_mismatch"] += 1

                if local_bad_columns:
                    column_errors += 1
                    summary[condition]["column_errors"] += 1

                if local_non_numeric:
                    non_numeric_rows += 1
                    summary[condition]["non_numeric_files"] += 1

                if local_non_finite:
                    non_finite_rows += 1
                    summary[condition]["non_finite_files"] += 1

                if local_timestamp_error:
                    timestamp_errors += 1
                    summary[condition]["timestamp_errors"] += 1

                if actual_rows > 0:
                    summary[condition]["rows"] += actual_rows

                if len(examples) < 10:
                    examples.append({
                        "subject": subject_id,
                        "condition": condition,
                        "task": task,
                        "wrist": wrist,
                        "file": filename,
                        "declared_rows": declared_rows,
                        "actual_rows": actual_rows,
                    })

    # --------------------------------------------------
    # 3. Find patient metadata without observations
    # --------------------------------------------------
    missing_observations = sorted(
        set(patients) - seen_subjects
    )

    # --------------------------------------------------
    # 4. Report results
    # --------------------------------------------------
    print("\n" + "=" * 75)
    print("RECORDING COUNTS BY DIAGNOSIS")
    print("=" * 75)

    for condition in sorted(summary):
        values = summary[condition]

        print(f"\n{condition}")
        print(f"  Recordings:       {values['recordings']}")
        print(f"  Existing files:   {values['existing_files']}")
        print(f"  Missing files:    {values['missing_files']}")
        print(f"  Total rows:       {values['rows']}")
        print(f"  Row mismatches:   {values['row_mismatch']}")

    print("\n" + "=" * 75)
    print("WRIST RECORDING COUNTS BY DIAGNOSIS")
    print("=" * 75)

    for condition in sorted(wrist_counts):
        print(f"\n{condition}")
        for wrist, count in wrist_counts[condition].most_common():
            print(f"  {wrist:<20} {count:>6}")

    print("\n" + "=" * 75)
    print("RECORDING TASK COUNTS")
    print("=" * 75)

    for condition in sorted(task_counts):
        print(f"\n{condition}")
        for task, count in task_counts[condition].most_common():
            print(f"  {task:<25} {count:>6}")

    print("\n" + "=" * 75)
    print("DATA QUALITY SUMMARY")
    print("=" * 75)

    print(f"Patients without observations: {len(missing_observations)}")
    print(f"Total recording references:    {recording_total}")
    print(f"Total sensor rows:             {total_rows:,}")
    print(f"Total recording size:          {total_bytes / (1024**2):.2f} MB")
    print(f"Row count mismatches:          {row_mismatches}")
    print(f"Files with wrong column count: {column_errors}")
    print(f"Files with non-numeric rows:   {non_numeric_rows}")
    print(f"Files with non-finite values:  {non_finite_rows}")
    print(f"Files with timestamp errors:   {timestamp_errors}")

    if sampling_intervals:
        average_interval = sum(sampling_intervals) / len(
            sampling_intervals
        )

        estimated_rate = 1.0 / average_interval

        print(f"\nAverage sampled interval: {average_interval:.6f} seconds")
        print(f"Estimated sampling rate:  {estimated_rate:.2f} Hz")

    print("\n" + "=" * 75)
    print("SAMPLE RECORDING MAPPINGS")
    print("=" * 75)

    for item in examples:
        print(item)

    if errors:
        print("\n" + "=" * 75)
        print(f"FIRST {min(30, len(errors))} METADATA ERRORS")
        print("=" * 75)

        for error in errors[:30]:
            print("[ERROR]", error)

        print(f"\nTotal metadata errors: {len(errors)}")
    else:
        print("\nNo metadata mapping errors detected.")

    if missing_observations:
        print("\nPatients without observations:")
        print(missing_observations[:30])

    print("\nAUDIT FINISHED - NO FILES MODIFIED.")


if __name__ == "__main__":
    main()
