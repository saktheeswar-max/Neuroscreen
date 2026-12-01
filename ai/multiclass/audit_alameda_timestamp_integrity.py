
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(
    "data/external/parkinsons_alameda/extracted/"
    "PD GeneActiv Dataset/GeneActiv Recordings"
)

OUTPUT = Path("ai/multiclass")
EXPECTED_INTERVAL_NS = 10_000_000  # 0.01 seconds = 100 Hz

TARGET_PATIENTS = {
    "unthylan",
    "steravel",
    "aviverep",
    "umustrop",
    "raircica",
    "atryponi",
}


def inspect_parquet(path):
    """Inspect timestamps in batches without loading sensor data."""

    parquet = pq.ParquetFile(path)
    columns = parquet.schema.names

    time_column = next(
        (name for name in ["time", "timestamp", "Timestamp", "T"]
         if name in columns),
        None
    )

    if time_column is None:
        raise ValueError("No timestamp column found")

    rows = 0
    null_count = 0
    duplicate_count = 0
    normal_count = 0
    short_interval_count = 0
    long_interval_count = 0

    minimum = None
    maximum = None
    min_interval = None
    max_interval = None
    previous = None

    for batch in parquet.iter_batches(
        columns=[time_column],
        batch_size=100_000
    ):
        column = batch.column(0)
        null_count += column.null_count

        # Remove nulls and convert timestamps to nanoseconds.
        column = pc.drop_null(column)

        if len(column) == 0:
            continue

        column = pc.cast(column, pa.timestamp("ns"))
        values = column.to_numpy(zero_copy_only=False)

        values = np.asarray(values).astype(
            "datetime64[ns]"
        ).view("int64")

        if len(values) == 0:
            continue

        rows += len(values)

        if minimum is None:
            minimum = int(values[0])

        maximum = int(values[-1])

        # Include the previous batch's last timestamp.
        if previous is not None:
            combined = np.concatenate(
                ([previous], values)
            )
        else:
            combined = values

        differences = np.diff(combined)

        if len(differences):
            duplicate_count += int(
                np.count_nonzero(differences == 0)
            )

            normal_count += int(
                np.count_nonzero(
                    differences == EXPECTED_INTERVAL_NS
                )
            )

            short_interval_count += int(
                np.count_nonzero(
                    (differences > 0)
                    & (differences < EXPECTED_INTERVAL_NS)
                )
            )

            long_interval_count += int(
                np.count_nonzero(
                    differences > EXPECTED_INTERVAL_NS
                )
            )

            valid_differences = differences[differences > 0]

            if len(valid_differences):
                batch_min = int(valid_differences.min())
                batch_max = int(valid_differences.max())

                min_interval = (
                    batch_min if min_interval is None
                    else min(min_interval, batch_min)
                )

                max_interval = (
                    batch_max if max_interval is None
                    else max(max_interval, batch_max)
                )

        previous = int(values[-1])

    def timestamp_string(value):
        if value is None:
            return None

        return str(
            pd.Timestamp(value, unit="ns")
        )

    return {
        "file": path.name,
        "rows": rows,
        "null_timestamps": null_count,
        "first_timestamp": timestamp_string(minimum),
        "last_timestamp": timestamp_string(maximum),
        "duplicate_intervals": duplicate_count,
        "expected_10ms_intervals": normal_count,
        "short_intervals": short_interval_count,
        "long_intervals": long_interval_count,
        "minimum_interval_ms": (
            min_interval / 1_000_000
            if min_interval is not None else None
        ),
        "maximum_interval_ms": (
            max_interval / 1_000_000
            if max_interval is not None else None
        ),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    file_results = []
    boundary_results = []

    metadata_files = sorted(ROOT.rglob("*_meta.json"))

    selected = []

    for metadata_path in metadata_files:
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        patient = str(
            metadata.get("patient_id", "")
        ).strip()

        if patient.casefold() in TARGET_PATIENTS:
            selected.append((metadata_path, metadata))

    print("=" * 90)
    print("ALAMEDA TIMESTAMP INTEGRITY AUDIT")
    print("=" * 90)
    print("Selected recording folders:", len(selected))

    for metadata_path, metadata in selected:
        patient = str(metadata.get("patient_id", "UNKNOWN"))
        recording_folder = metadata_path.parent

        parquet_files = sorted(
            recording_folder.rglob("*.parquet")
        )

        print("\n" + "-" * 90)
        print("PATIENT:", patient)
        print("FOLDER:", recording_folder.name)
        print("CALIBRATION:", metadata.get("CalibOK"))
        print("PARQUET FILES:", len(parquet_files))

        recording_file_results = []

        for parquet_path in parquet_files:
            try:
                result = inspect_parquet(parquet_path)

                result.update({
                    "patient_id": patient,
                    "recording_folder": recording_folder.name,
                    "calib_ok": metadata.get("CalibOK"),
                    "metadata_start": metadata.get("StartTime"),
                    "metadata_end": metadata.get("EndTime"),
                })

                file_results.append(result)
                recording_file_results.append(result)

                print(
                    parquet_path.name,
                    "| rows:", result["rows"],
                    "| duplicates:", result["duplicate_intervals"],
                    "| short:", result["short_intervals"],
                    "| long:", result["long_intervals"],
                    "| null:", result["null_timestamps"]
                )

            except Exception as exc:
                print("ERROR:", parquet_path.name, exc)

        # Check the boundary between consecutive daily files.
        for previous, current in zip(
            recording_file_results,
            recording_file_results[1:]
        ):
            if not previous["last_timestamp"] or not current["first_timestamp"]:
                continue

            previous_time = pd.Timestamp(
                previous["last_timestamp"]
            )
            current_time = pd.Timestamp(
                current["first_timestamp"]
            )

            difference_ms = (
                current_time - previous_time
            ).total_seconds() * 1000

            boundary_results.append({
                "patient_id": patient,
                "recording_folder": recording_folder.name,
                "previous_file": previous["file"],
                "next_file": current["file"],
                "previous_last_timestamp": previous["last_timestamp"],
                "next_first_timestamp": current["first_timestamp"],
                "boundary_difference_ms": difference_ms,
                "shared_timestamp": difference_ms == 0,
                "expected_10ms_boundary": difference_ms == 10,
            })

    files_df = pd.DataFrame(file_results)
    boundaries_df = pd.DataFrame(boundary_results)

    files_path = OUTPUT / "alameda_timestamp_quality_report.csv"
    boundaries_path = OUTPUT / "alameda_file_boundary_report.csv"

    files_df.to_csv(files_path, index=False)
    boundaries_df.to_csv(boundaries_path, index=False)

    print("\n" + "=" * 90)
    print("AUDIT SUMMARY")
    print("=" * 90)

    print("Parquet files inspected:", len(files_df))

    if not files_df.empty:
        print(
            "Total timestamp rows:",
            f"{files_df['rows'].sum():,}"
        )
        print(
            "Internal duplicate intervals:",
            f"{files_df['duplicate_intervals'].sum():,}"
        )
        print(
            "Unexpected short intervals:",
            f"{files_df['short_intervals'].sum():,}"
        )
        print(
            "Long intervals:",
            f"{files_df['long_intervals'].sum():,}"
        )
        print(
            "Null timestamps:",
            f"{files_df['null_timestamps'].sum():,}"
        )

    print("File boundaries checked:", len(boundaries_df))

    if not boundaries_df.empty:
        print(
            "Shared timestamp boundaries:",
            int(boundaries_df["shared_timestamp"].sum())
        )
        print(
            "Boundaries with 10ms difference:",
            int(boundaries_df["expected_10ms_boundary"].sum())
        )

    print("\nReports saved:")
    print(files_path)
    print(boundaries_path)


if __name__ == "__main__":
    main()
