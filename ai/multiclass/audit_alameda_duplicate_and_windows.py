
from pathlib import Path
from datetime import datetime
import csv
import numpy as np
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RECORDINGS_ROOT = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

OUTPUT_DIR = PROJECT_ROOT / "ai" / "multiclass"

SAMPLE_RATE = 100
WINDOW_SIZE = 512
EXPECTED_INTERVAL = 1.0 / SAMPLE_RATE

# Allow small timestamp rounding differences.
TIMESTAMP_TOLERANCE = 0.002

BATCH_SIZE = 100_000

DUPLICATE_GROUPS = [
    ("RegeBiT", "sTeravEl"),
]


# ============================================================
# 2. TIMESTAMP CONVERSION
# ============================================================

def get_timestamp_seconds(value):
    """
    Convert datetime, numpy datetime64 or numeric timestamps
    into Unix timestamp seconds.
    """

    if value is None:
        return None

    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return None

        return float(
            value.astype("datetime64[ns]").astype(np.int64)
        ) / 1_000_000_000

    if isinstance(value, datetime):
        return value.timestamp()

    if hasattr(value, "timestamp"):
        return value.timestamp()

    try:
        result = float(value)

        if not np.isfinite(result):
            return None

        return result

    except (TypeError, ValueError, OverflowError):
        return None


# ============================================================
# 3. RECORDING FILE HELPERS
# ============================================================

def get_parquet_files(folder):
    return sorted(folder.glob("*.parquet"))


def get_recording_folders():
    return sorted(
        folder
        for folder in RECORDINGS_ROOT.iterdir()
        if folder.is_dir() and get_parquet_files(folder)
    )


# ============================================================
# 4. RECORDING QUALITY AUDIT
# ============================================================

def inspect_recording(folder):

    files = get_parquet_files(folder)

    total_rows = 0
    valid_rows = 0
    missing_rows = 0
    null_timestamp_rows = 0

    longest_valid_run = 0
    current_valid_run = 0

    valid_windows = 0

    duplicate_timestamps = 0
    irregular_intervals = 0
    negative_intervals = 0

    previous_timestamp = None
    previous_row_was_valid = False

    first_timestamp = None
    last_timestamp = None

    for file_index, file_path in enumerate(files, 1):

        parquet_file = pq.ParquetFile(file_path)

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["x", "y", "z", "time"]
        ):

            x = batch["x"].to_numpy(zero_copy_only=False)
            y = batch["y"].to_numpy(zero_copy_only=False)
            z = batch["z"].to_numpy(zero_copy_only=False)

            times = batch["time"].to_numpy(
                zero_copy_only=False
            )

            valid = (
                np.isfinite(x)
                & np.isfinite(y)
                & np.isfinite(z)
            )

            for i in range(len(valid)):

                total_rows += 1

                if valid[i]:
                    valid_rows += 1
                else:
                    missing_rows += 1

                timestamp = get_timestamp_seconds(times[i])

                # Missing timestamp breaks continuity.
                if timestamp is None:

                    null_timestamp_rows += 1

                    if current_valid_run >= WINDOW_SIZE:
                        valid_windows += (
                            current_valid_run // WINDOW_SIZE
                        )

                    current_valid_run = 0
                    previous_timestamp = None
                    previous_row_was_valid = False

                    continue

                if first_timestamp is None:
                    first_timestamp = timestamp

                last_timestamp = timestamp

                continuous = False

                if previous_timestamp is not None:

                    delta = timestamp - previous_timestamp

                    if abs(delta) < 1e-12:
                        duplicate_timestamps += 1

                    elif delta < 0:
                        negative_intervals += 1

                    elif abs(
                        delta - EXPECTED_INTERVAL
                    ) <= TIMESTAMP_TOLERANCE:
                        continuous = True

                    else:
                        irregular_intervals += 1

                if valid[i]:

                    if continuous and previous_row_was_valid:
                        current_valid_run += 1

                    else:

                        if current_valid_run >= WINDOW_SIZE:
                            valid_windows += (
                                current_valid_run // WINDOW_SIZE
                            )

                        current_valid_run = 1

                    longest_valid_run = max(
                        longest_valid_run,
                        current_valid_run
                    )

                else:

                    if current_valid_run >= WINDOW_SIZE:
                        valid_windows += (
                            current_valid_run // WINDOW_SIZE
                        )

                    current_valid_run = 0

                previous_timestamp = timestamp
                previous_row_was_valid = bool(valid[i])

        print(
            f"    Processed file {file_index}/{len(files)}: "
            f"{file_path.name}"
        )

    # Count the final continuous run.
    if current_valid_run >= WINDOW_SIZE:
        valid_windows += current_valid_run // WINDOW_SIZE

    missing_percentage = (
        100 * missing_rows / total_rows
        if total_rows else 100
    )

    longest_valid_seconds = (
        longest_valid_run / SAMPLE_RATE
    )

    # Provisional screening only, not final dataset acceptance.
    if missing_percentage > 80 or longest_valid_seconds < 5:
        quality = "QUARANTINE"

    elif missing_percentage > 20:
        quality = "PARTIAL"

    else:
        quality = "REVIEW_ACCEPTANCE"

    return {
        "recording": folder.name,
        "files": len(files),
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "missing_rows": missing_rows,
        "missing_percentage": round(missing_percentage, 3),
        "null_timestamp_rows": null_timestamp_rows,
        "longest_valid_run_samples": longest_valid_run,
        "longest_valid_run_seconds": round(
            longest_valid_seconds, 2
        ),
        "valid_512_windows": valid_windows,
        "duplicate_timestamps": duplicate_timestamps,
        "irregular_intervals": irregular_intervals,
        "negative_intervals": negative_intervals,
        "first_timestamp": (
            datetime.fromtimestamp(first_timestamp).isoformat()
            if first_timestamp is not None else ""
        ),
        "last_timestamp": (
            datetime.fromtimestamp(last_timestamp).isoformat()
            if last_timestamp is not None else ""
        ),
        "quality": quality,
    }


# ============================================================
# 5. DUPLICATE RECORDING COMPARISON
# ============================================================

def compare_recordings(folder_a, folder_b):

    files_a = {
        file.name: file
        for file in get_parquet_files(folder_a)
    }

    files_b = {
        file.name: file
        for file in get_parquet_files(folder_b)
    }

    common_names = sorted(
        set(files_a) & set(files_b)
    )

    results = []

    if not common_names:
        print("No matching Parquet filenames.")
        return results

    for filename in common_names:

        print(f"    Comparing {filename}")

        file_a = pq.ParquetFile(files_a[filename])
        file_b = pq.ParquetFile(files_b[filename])

        rows_a = file_a.metadata.num_rows
        rows_b = file_b.metadata.num_rows

        if rows_a != rows_b:

            results.append({
                "folder_a": folder_a.name,
                "folder_b": folder_b.name,
                "file": filename,
                "rows_a": rows_a,
                "rows_b": rows_b,
                "timestamps_identical": False,
                "xyz_identical": False,
                "result": "DIFFERENT_ROW_COUNTS",
            })

            continue

        timestamps_identical = True
        xyz_identical = True

        iterator_a = file_a.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["x", "y", "z", "time"]
        )

        iterator_b = file_b.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["x", "y", "z", "time"]
        )

        for batch_a, batch_b in zip(iterator_a, iterator_b):

            for column in ["time", "x", "y", "z"]:

                values_a = batch_a[column].to_numpy(
                    zero_copy_only=False
                )

                values_b = batch_b[column].to_numpy(
                    zero_copy_only=False
                )

                if column == "time":

                    # Compare timestamp values after normalization.
                    seconds_a = [
                        get_timestamp_seconds(v)
                        for v in values_a
                    ]

                    seconds_b = [
                        get_timestamp_seconds(v)
                        for v in values_b
                    ]

                    if seconds_a != seconds_b:
                        timestamps_identical = False

                else:

                    if not np.array_equal(
                        values_a,
                        values_b,
                        equal_nan=True
                    ):
                        xyz_identical = False

        if timestamps_identical and xyz_identical:
            result = "EXACT_DUPLICATE"

        elif timestamps_identical:
            result = "SAME_TIMESTAMPS_DIFFERENT_SIGNAL"

        else:
            result = "NOT_EXACT_DUPLICATE"

        results.append({
            "folder_a": folder_a.name,
            "folder_b": folder_b.name,
            "file": filename,
            "rows_a": rows_a,
            "rows_b": rows_b,
            "timestamps_identical": timestamps_identical,
            "xyz_identical": xyz_identical,
            "result": result,
        })

    return results


# ============================================================
# 6. CSV EXPORT
# ============================================================

def save_csv(path, rows):

    if not rows:
        print(f"No records to save: {path.name}")
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# ============================================================
# 7. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not RECORDINGS_ROOT.exists():
        raise FileNotFoundError(
            f"Recording directory not found:\n{RECORDINGS_ROOT}"
        )

    folders = get_recording_folders()

    print("=" * 70)
    print("ALAMEDA PARKINSON'S DATASET QUALITY AUDIT")
    print("=" * 70)

    print(f"Recording folders found: {len(folders)}")

    # --------------------------------------------------------
    # A. Quality audit
    # --------------------------------------------------------

    quality_results = []

    for index, folder in enumerate(folders, 1):

        print(
            f"\n[{index}/{len(folders)}] "
            f"Inspecting: {folder.name}"
        )

        try:

            result = inspect_recording(folder)
            quality_results.append(result)

            print(
                f"Missing: {result['missing_percentage']}% | "
                f"Longest valid run: "
                f"{result['longest_valid_run_seconds']} sec | "
                f"Usable windows: "
                f"{result['valid_512_windows']} | "
                f"Quality: {result['quality']}"
            )

        except Exception as error:

            print(f"ERROR: {folder.name}: {error}")

    quality_path = (
        OUTPUT_DIR / "alameda_final_recording_quality.csv"
    )

    save_csv(quality_path, quality_results)

    # --------------------------------------------------------
    # B. Duplicate audit
    # --------------------------------------------------------

    duplicate_results = []

    for name_a, name_b in DUPLICATE_GROUPS:

        group_a = [
            folder for folder in folders
            if name_a.casefold() in folder.name.casefold()
        ]

        group_b = [
            folder for folder in folders
            if name_b.casefold() in folder.name.casefold()
        ]

        print(
            f"\nComparing candidate groups: "
            f"{name_a} vs {name_b}"
        )

        if not group_a or not group_b:

            print("One or both groups were not found.")
            continue

        for folder_a in group_a:

            for folder_b in group_b:

                print(f"\nA: {folder_a.name}")
                print(f"B: {folder_b.name}")

                try:

                    results = compare_recordings(
                        folder_a,
                        folder_b
                    )

                    duplicate_results.extend(results)

                except Exception as error:

                    print(
                        f"Comparison error: {error}"
                    )

    duplicate_path = (
        OUTPUT_DIR / "alameda_duplicate_comparison.csv"
    )

    save_csv(duplicate_path, duplicate_results)

    # --------------------------------------------------------
    # C. Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL AUDIT SUMMARY")
    print("=" * 70)

    print(f"Recording folders: {len(folders)}")
    print(f"Successfully inspected: {len(quality_results)}")

    for category in [
        "REVIEW_ACCEPTANCE",
        "PARTIAL",
        "QUARANTINE"
    ]:

        count = sum(
            row["quality"] == category
            for row in quality_results
        )

        print(f"{category}: {count}")

    print("\nDuplicate comparison summary:")

    for row in duplicate_results:

        print(
            f"{row['folder_a']} vs {row['folder_b']} | "
            f"{row['file']} | {row['result']}"
        )

    print("\nGenerated reports:")
    print(quality_path)
    print(duplicate_path)

    print("\nAudit completed successfully.")


if __name__ == "__main__":
    main()
