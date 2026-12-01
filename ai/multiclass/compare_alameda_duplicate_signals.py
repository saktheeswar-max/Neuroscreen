
from pathlib import Path
import csv
import numpy as np
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RECORDINGS_ROOT = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

OUTPUT = ROOT / "ai" / "multiclass" / "alameda_duplicate_signal_report.csv"

BATCH_SIZE = 100_000

GROUP_A = "RegeBiT"
GROUP_B = "sTeravEl"


# ============================================================
# FIND RECORDING FOLDERS
# ============================================================

def find_folder(name):

    return [
        p for p in RECORDINGS_ROOT.iterdir()
        if p.is_dir() and name.casefold() in p.name.casefold()
    ]


# ============================================================
# MATCH FILES BY DATE
# ============================================================

def get_daily_files(folder):

    result = {}

    for path in folder.glob("*.parquet"):

        # Example: RegeBiT_data_2023-07-22.parquet
        date = path.stem[-10:]

        if len(date) == 10 and date[4] == "-" and date[7] == "-":
            result[date] = path

    return result


# ============================================================
# COMPARE TWO PARQUET FILES
# ============================================================

def compare_files(path_a, path_b):

    parquet_a = pq.ParquetFile(path_a)
    parquet_b = pq.ParquetFile(path_b)

    if parquet_a.metadata.num_rows != parquet_b.metadata.num_rows:

        return {
            "rows_a": parquet_a.metadata.num_rows,
            "rows_b": parquet_b.metadata.num_rows,
            "timestamp_match_percent": 0.0,
            "xyz_match_percent": 0.0,
            "valid_pair_rows": 0,
            "result": "DIFFERENT_ROW_COUNTS",
        }

    total = 0
    timestamp_matches = 0
    xyz_matches = 0
    valid_pair_rows = 0

    iterator_a = parquet_a.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["x", "y", "z", "time"]
    )

    iterator_b = parquet_b.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["x", "y", "z", "time"]
    )

    for batch_a, batch_b in zip(iterator_a, iterator_b):

        total += batch_a.num_rows

        # Compare timestamps.
        time_a = batch_a["time"].to_pylist()
        time_b = batch_b["time"].to_pylist()

        for a, b in zip(time_a, time_b):
            if a == b:
                timestamp_matches += 1

        # Compare sensor axes.
        axes_match = np.ones(batch_a.num_rows, dtype=bool)

        valid_a = np.ones(batch_a.num_rows, dtype=bool)
        valid_b = np.ones(batch_b.num_rows, dtype=bool)

        for axis in ["x", "y", "z"]:

            a = batch_a[axis].to_numpy(zero_copy_only=False)
            b = batch_b[axis].to_numpy(zero_copy_only=False)

            finite_a = np.isfinite(a)
            finite_b = np.isfinite(b)

            valid_a &= finite_a
            valid_b &= finite_b

            axes_match &= (
                finite_a & finite_b & (a == b)
            )

        both_valid = valid_a & valid_b

        valid_pair_rows += int(both_valid.sum())
        xyz_matches += int(axes_match.sum())

    timestamp_percent = (
        timestamp_matches / total * 100 if total else 0
    )

    xyz_percent = (
        xyz_matches / valid_pair_rows * 100
        if valid_pair_rows else 0
    )

    if timestamp_percent == 100 and xyz_percent == 100:
        result = "EXACT_SIGNAL_DUPLICATE"

    elif timestamp_percent == 100 and xyz_percent > 99:
        result = "NEAR_IDENTICAL_SIGNAL"

    elif timestamp_percent == 100:
        result = "SAME_TIMESTAMPS_DIFFERENT_SIGNAL"

    else:
        result = "DIFFERENT_RECORDINGS"

    return {
        "rows_a": parquet_a.metadata.num_rows,
        "rows_b": parquet_b.metadata.num_rows,
        "timestamp_match_percent": round(timestamp_percent, 6),
        "xyz_match_percent": round(xyz_percent, 6),
        "valid_pair_rows": valid_pair_rows,
        "result": result,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    folders_a = find_folder(GROUP_A)
    folders_b = find_folder(GROUP_B)

    print("RegeBiT folders:", len(folders_a))
    print("sTeravEl folders:", len(folders_b))

    if not folders_a or not folders_b:
        raise RuntimeError("Could not find both recording groups.")

    reports = []

    for folder_a in folders_a:

        files_a = get_daily_files(folder_a)

        for folder_b in folders_b:

            files_b = get_daily_files(folder_b)

            common_dates = sorted(
                set(files_a) & set(files_b)
            )

            if not common_dates:
                continue

            print("\nComparing:")
            print(folder_a.name)
            print(folder_b.name)

            for date in common_dates:

                print("Date:", date)

                result = compare_files(
                    files_a[date],
                    files_b[date]
                )

                result["date"] = date
                result["recording_a"] = folder_a.name
                result["recording_b"] = folder_b.name

                reports.append(result)

                print("Timestamp match:", result["timestamp_match_percent"], "%")
                print("XYZ match:", result["xyz_match_percent"], "%")
                print("Result:", result["result"])

    if not reports:
        print("\nNo common recording dates found.")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=reports[0].keys()
        )

        writer.writeheader()
        writer.writerows(reports)

    print("\nComparison completed.")
    print("Report saved:", OUTPUT)


if __name__ == "__main__":
    main()
