
from pathlib import Path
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

BATCH_SIZE = 100_000

# Numerical tolerance for comparing sensor values.
# Exact comparison is also reported separately.
ABS_TOLERANCE = 1e-6
REL_TOLERANCE = 1e-5

# First comparison: the two July recordings.
PARTICIPANT_KEY = "066996"
GROUP_A = "RegeBiT"
GROUP_B = "sTeravEl"

# The common sensor columns.
SENSOR_COLUMNS = ["x", "y", "z"]


# ============================================================
# 2. HELPERS
# ============================================================

def get_timestamp(value):
    """Convert timestamp to nanoseconds for reliable matching."""

    if value is None:
        return None

    if isinstance(value, np.datetime64):

        if np.isnat(value):
            return None

        return int(
            value.astype("datetime64[ns]").astype(np.int64)
        )

    if hasattr(value, "timestamp"):

        return int(round(value.timestamp() * 1_000_000_000))

    try:
        return int(value)

    except (TypeError, ValueError, OverflowError):
        return None


def find_recording_folder(group_name, participant_key):

    matches = [
        folder
        for folder in RECORDINGS_ROOT.iterdir()
        if folder.is_dir()
        and group_name.casefold() in folder.name.casefold()
        and participant_key in folder.name
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"Expected one {group_name} folder for "
            f"{participant_key}, found {len(matches)}:\n"
            + "\n".join(str(p) for p in matches)
        )

    return matches[0]


def load_recording_index(folder):
    """
    Build timestamp -> sensor values index.

    Only valid rows are retained.
    If duplicate timestamps exist, the first valid row is retained.
    """

    index = {}

    parquet_files = sorted(folder.glob("*.parquet"))

    print(f"\nReading {folder.name}")
    print(f"Parquet files: {len(parquet_files)}")

    duplicate_timestamp_rows = 0
    invalid_rows = 0
    total_rows = 0

    for file_number, file_path in enumerate(parquet_files, 1):

        parquet = pq.ParquetFile(file_path)

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["time", "x", "y", "z"]
        ):

            timestamps = batch["time"].to_numpy(
                zero_copy_only=False
            )

            x = batch["x"].to_numpy(
                zero_copy_only=False
            )

            y = batch["y"].to_numpy(
                zero_copy_only=False
            )

            z = batch["z"].to_numpy(
                zero_copy_only=False
            )

            valid = (
                np.isfinite(x)
                & np.isfinite(y)
                & np.isfinite(z)
            )

            for i in range(len(timestamps)):

                total_rows += 1

                if not valid[i]:

                    invalid_rows += 1
                    continue

                timestamp = get_timestamp(timestamps[i])

                if timestamp is None:
                    invalid_rows += 1
                    continue

                if timestamp in index:

                    duplicate_timestamp_rows += 1
                    continue

                index[timestamp] = (
                    float(x[i]),
                    float(y[i]),
                    float(z[i])
                )

        print(
            f"  Processed {file_number}/{len(parquet_files)}: "
            f"{file_path.name}"
        )

    return {
        "index": index,
        "total_rows": total_rows,
        "valid_rows": len(index),
        "invalid_rows": invalid_rows,
        "duplicate_timestamp_rows": duplicate_timestamp_rows,
    }


# ============================================================
# 3. COMPARE RECORDINGS
# ============================================================

def compare_recordings(data_a, data_b):

    index_a = data_a["index"]
    index_b = data_b["index"]

    timestamps_a = set(index_a.keys())
    timestamps_b = set(index_b.keys())

    common_timestamps = sorted(
        timestamps_a.intersection(timestamps_b)
    )

    only_a = len(timestamps_a - timestamps_b)
    only_b = len(timestamps_b - timestamps_a)

    exact_equal_rows = 0
    close_equal_rows = 0

    absolute_errors = []
    squared_errors = []

    for timestamp in common_timestamps:

        values_a = np.asarray(
            index_a[timestamp],
            dtype=np.float64
        )

        values_b = np.asarray(
            index_b[timestamp],
            dtype=np.float64
        )

        if np.array_equal(values_a, values_b):

            exact_equal_rows += 1

        if np.allclose(
            values_a,
            values_b,
            atol=ABS_TOLERANCE,
            rtol=REL_TOLERANCE
        ):

            close_equal_rows += 1

        differences = np.abs(values_a - values_b)

        absolute_errors.extend(differences.tolist())

        squared_errors.extend(
            (values_a - values_b) ** 2
        )

    matched = len(common_timestamps)

    if matched:

        exact_percentage = (
            exact_equal_rows / matched * 100
        )

        close_percentage = (
            close_equal_rows / matched * 100
        )

        mae = float(np.mean(absolute_errors))

        rmse = float(
            np.sqrt(np.mean(squared_errors))
        )

        first_common = common_timestamps[0]
        last_common = common_timestamps[-1]

    else:

        exact_percentage = 0.0
        close_percentage = 0.0
        mae = None
        rmse = None
        first_common = None
        last_common = None

    return {
        "recording_a_rows": len(index_a),
        "recording_b_rows": len(index_b),
        "common_timestamps": matched,
        "timestamps_only_a": only_a,
        "timestamps_only_b": only_b,
        "exact_equal_rows": exact_equal_rows,
        "exact_equal_percentage": round(
            exact_percentage, 6
        ),
        "close_equal_rows": close_equal_rows,
        "close_equal_percentage": round(
            close_percentage, 6
        ),
        "mae_xyz": mae,
        "rmse_xyz": rmse,
        "first_common_timestamp_ns": first_common,
        "last_common_timestamp_ns": last_common,
    }


# ============================================================
# 4. SAVE REPORT
# ============================================================

def save_report(result, folder_a, folder_b):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = (
        OUTPUT_DIR
        / "alameda_cross_recording_duplicate_report.csv"
    )

    row = {
        "recording_a": folder_a.name,
        "recording_b": folder_b.name,
        **result,
    }

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=row.keys()
        )

        writer.writeheader()
        writer.writerow(row)

    print(f"\nReport saved: {report_path}")


# ============================================================
# 5. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ALAMEDA CROSS-RECORDING DUPLICATE AUDIT")
    print("=" * 70)

    if not RECORDINGS_ROOT.exists():

        raise FileNotFoundError(
            f"Recording folder not found:\n{RECORDINGS_ROOT}"
        )

    folder_a = find_recording_folder(
        GROUP_A,
        PARTICIPANT_KEY
    )

    folder_b = find_recording_folder(
        GROUP_B,
        PARTICIPANT_KEY
    )

    print("\nSelected recordings:")
    print("A:", folder_a.name)
    print("B:", folder_b.name)

    data_a = load_recording_index(folder_a)
    data_b = load_recording_index(folder_b)

    print("\nRecording inventory:")

    for name, data in [
        ("A", data_a),
        ("B", data_b)
    ]:

        print(
            f"{name}: total={data['total_rows']:,}, "
            f"valid={data['valid_rows']:,}, "
            f"invalid={data['invalid_rows']:,}, "
            f"duplicate timestamps="
            f"{data['duplicate_timestamp_rows']:,}"
        )

    print("\nComparing matched timestamps...")

    result = compare_recordings(data_a, data_b)

    save_report(result, folder_a, folder_b)

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    for key, value in result.items():

        print(f"{key}: {value}")

    print("\nInterpretation:")

    if result["common_timestamps"] == 0:

        print(
            "No common timestamps. "
            "The recordings cannot be compared by timestamp."
        )

    elif result["exact_equal_percentage"] == 100:

        print(
            "All matched XYZ rows are exactly equal. "
            "This is strong evidence of duplicated sensor data."
        )

    elif result["close_equal_percentage"] >= 99.9:

        print(
            "Almost all matched XYZ rows are numerically close. "
            "Investigate possible duplicated or transformed signals."
        )

    else:

        print(
            "The recordings are not exact duplicates based "
            "on the matched timestamps and XYZ values."
        )

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
