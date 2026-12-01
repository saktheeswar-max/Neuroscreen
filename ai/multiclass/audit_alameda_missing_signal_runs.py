
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

RECORDING_ROOT = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

OUTPUT_DIR = ROOT / "docs" / "dataset_audit" / "alameda"

OUTPUT_RUNS = OUTPUT_DIR / "alameda_missing_signal_runs_v2.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "alameda_missing_signal_run_summary_v2.csv"

CANDIDATES = [
    "2_atRYpONi_right_wrist_M6_2023-05-08",
    "13_UnTHYLAN_right_wrist_066532_2023-02-13_2023-02-20",
    "4_UMustRop_left_wrist_M3_2023-02-02",
    "4_UMustRop_left_wrist_M6_2023-06-14",
    "4_UMustRop_right_wrist_066538_2023-10-06_2023-10-13",
    "7_EnTenTiO_right_wrist_M3_2023-01-27",
    "8_ASKildeC_right_wrist_M3_2023-02-10",
]

BATCH_SIZE = 250_000
EXPECTED_INTERVAL_US = 10_000
AXES = ["x", "y", "z"]


def get_missing_mask(array):
    values = array.to_numpy(zero_copy_only=False)
    return ~np.isfinite(values.astype(np.float64))


def process_recording(folder_name):

    folder = RECORDING_ROOT / folder_name

    if not folder.exists():
        raise FileNotFoundError(folder)

    files = sorted(folder.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(folder)

    print(f"\nProcessing: {folder_name}")

    total_rows = 0
    missing_counts = {axis: 0 for axis in AXES}
    axis_mask_mismatch_rows = 0

    # Open run persists across batch and file boundaries.
    open_run = None
    runs = []

    previous_timestamp_us = None
    previous_row_missing = False

    def close_open_run():
        nonlocal open_run

        if open_run is not None:
            runs.append(open_run)
            open_run = None

    for file_path in files:

        print("  File:", file_path.name)

        parquet = pq.ParquetFile(file_path)

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["x", "y", "z", "time"],
        ):

            n = batch.num_rows
            total_rows += n

            masks = {}

            for axis in AXES:
                array = batch.column(
                    batch.schema.get_field_index(axis)
                )

                masks[axis] = get_missing_mask(array)
                missing_counts[axis] += int(masks[axis].sum())

            common = masks["x"] & masks["y"] & masks["z"]

            # Count rows where axes do not share the same missing mask.
            mismatch = (
                (masks["x"] != masks["y"])
                | (masks["y"] != masks["z"])
            )

            axis_mask_mismatch_rows += int(mismatch.sum())

            time_array = batch.column(
                batch.schema.get_field_index("time")
            )

            timestamps = time_array.to_numpy(
                zero_copy_only=False
            ).astype("datetime64[us]")

            if np.isnat(timestamps).any():
                raise ValueError(
                    f"Null timestamps in {file_path.name}"
                )

            ts_us = timestamps.astype(np.int64)

            if n == 0:
                continue

            # Determine whether the previous batch/file run
            # continues into this batch.
            continues_from_previous = (
                open_run is not None
                and previous_row_missing
                and bool(common[0])
                and previous_timestamp_us is not None
                and ts_us[0] - previous_timestamp_us
                    == EXPECTED_INTERVAL_US
            )

            if open_run is not None and not continues_from_previous:
                close_open_run()

            # Find missing-run starts and ends within this batch.
            padded = np.concatenate((
                np.array([False]),
                common,
                np.array([False]),
            ))

            changes = np.diff(padded.astype(np.int8))

            starts = np.flatnonzero(changes == 1)
            ends = np.flatnonzero(changes == -1)

            for start, end in zip(starts, ends):

                start = int(start)
                end = int(end)

                start_time = timestamps[start]
                end_time = timestamps[end - 1]
                sample_count = end - start

                # First run may continue from preceding batch/file.
                if start == 0 and continues_from_previous:

                    open_run["end_timestamp"] = end_time
                    open_run["missing_samples"] += sample_count

                else:

                    # A new run starts.
                    if open_run is not None:
                        close_open_run()

                    open_run = {
                        "recording_id": folder_name,
                        "first_daily_file": file_path.name,
                        "last_daily_file": file_path.name,
                        "start_timestamp": start_time,
                        "end_timestamp": end_time,
                        "missing_samples": sample_count,
                    }

                # If this run ends before the batch ends,
                # it is complete.
                if end < n:
                    open_run["last_daily_file"] = file_path.name
                    close_open_run()

                else:
                    # Run reaches batch end; retain for next batch.
                    open_run["last_daily_file"] = file_path.name

            # If there were no missing runs in this batch,
            # any previously open run has already ended.
            previous_timestamp_us = int(ts_us[-1])
            previous_row_missing = bool(common[-1])

        print("    Rows processed:", f"{total_rows:,}")

    # Close any run still open after final file.
    close_open_run()

    run_df = pd.DataFrame(runs)

    if not run_df.empty:

        run_df["duration_seconds"] = (
            run_df["end_timestamp"] - run_df["start_timestamp"]
        ).dt.total_seconds()

        run_df = run_df.sort_values("start_timestamp")

    total_missing = int(
        run_df["missing_samples"].sum()
    ) if not run_df.empty else 0

    summary = {
        "recording_id": folder_name,
        "daily_files": len(files),
        "total_rows": total_rows,
        "x_missing": missing_counts["x"],
        "y_missing": missing_counts["y"],
        "z_missing": missing_counts["z"],
        "axis_mask_mismatch_rows": axis_mask_mismatch_rows,
        "continuous_missing_runs": len(run_df),
        "run_missing_samples": total_missing,
        "longest_missing_run_samples": (
            int(run_df["missing_samples"].max())
            if not run_df.empty else 0
        ),
        "longest_missing_run_seconds": (
            float(run_df["duration_seconds"].max())
            if not run_df.empty else 0.0
        ),
    }

    # Verify that common runs account for all missing samples
    # when all three axis masks are identical.
    summary["run_count_matches_axis_missing"] = (
        missing_counts["x"] == missing_counts["y"]
        == missing_counts["z"] == total_missing
        and axis_mask_mismatch_rows == 0
    )

    return run_df, summary


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_runs = []
    summaries = []

    for folder_name in CANDIDATES:

        run_df, summary = process_recording(folder_name)

        if not run_df.empty:
            all_runs.append(run_df)

        summaries.append(summary)

    if all_runs:
        runs_df = pd.concat(all_runs, ignore_index=True)
    else:
        runs_df = pd.DataFrame()

    summary_df = pd.DataFrame(summaries)

    runs_df.to_csv(OUTPUT_RUNS, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    print("\n========== CORRECTED MISSING RUN SUMMARY ==========")

    print(
        summary_df[
            [
                "recording_id",
                "x_missing",
                "continuous_missing_runs",
                "longest_missing_run_samples",
                "longest_missing_run_seconds",
                "axis_mask_mismatch_rows",
                "run_count_matches_axis_missing",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(OUTPUT_RUNS)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
