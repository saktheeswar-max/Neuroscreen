
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RECORDING_ROOT = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

OUTPUT_DIR = ROOT / "docs" / "dataset_audit" / "alameda"

OUTPUT_DAILY = OUTPUT_DIR / "alameda_valid_windows_daily.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "alameda_valid_windows_summary.csv"

CANDIDATES = [
    "2_atRYpONi_right_wrist_M6_2023-05-08",
    "13_UnTHYLAN_right_wrist_066532_2023-02-13_2023-02-20",
    "4_UMustRop_left_wrist_M3_2023-02-02",
    "4_UMustRop_left_wrist_M6_2023-06-14",
    "4_UMustRop_right_wrist_066538_2023-10-06_2023-10-13",
    "7_EnTenTiO_right_wrist_M3_2023-01-27",
    "8_ASKildeC_right_wrist_M3_2023-02-10",
]

WINDOW_SIZE = 512
STRIDE = 256
BATCH_SIZE = 250_000
EXPECTED_INTERVAL_US = 10_000

AXES = ["x", "y", "z"]


# --------------------------------------------------
# PROCESS ONE DAILY PARQUET FILE
# --------------------------------------------------

def process_daily_file(file_path, recording_id):

    parquet = pq.ParquetFile(file_path)

    total_rows = 0
    valid_windows = 0
    invalid_signal_windows = 0
    invalid_timing_windows = 0
    invalid_both_windows = 0

    # Pending rows allow windows to continue across batch boundaries.
    pending_values = np.empty((0, 3), dtype=np.float32)
    pending_times = np.empty(0, dtype=np.int64)

    pending_start = 0
    next_window_start = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["x", "y", "z", "time"],
    ):

        n = batch.num_rows

        if n == 0:
            continue

        values = np.column_stack([
            batch.column(
                batch.schema.get_field_index(axis)
            ).to_numpy(zero_copy_only=False)
            for axis in AXES
        ]).astype(np.float32, copy=False)

        timestamps = (
            batch.column(
                batch.schema.get_field_index("time")
            )
            .to_numpy(zero_copy_only=False)
            .astype("datetime64[us]")
        )

        if np.isnat(timestamps).any():
            raise ValueError(
                f"Null timestamps found in {file_path}"
            )

        timestamps_us = timestamps.astype(np.int64)

        # Append current batch to pending rows.
        combined_values = np.concatenate(
            [pending_values, values], axis=0
        )

        combined_times = np.concatenate(
            [pending_times, timestamps_us]
        )

        global_end = total_rows + n

        # Evaluate all complete windows available.
        while next_window_start + WINDOW_SIZE <= global_end:

            local_start = next_window_start - pending_start
            local_end = local_start + WINDOW_SIZE

            window_values = combined_values[
                local_start:local_end
            ]

            window_times = combined_times[
                local_start:local_end
            ]

            # Check sensor data validity.
            signal_valid = bool(
                np.isfinite(window_values).all()
            )

            # Every adjacent timestamp must be exactly 10 ms apart.
            intervals = np.diff(window_times)

            timing_valid = bool(
                np.all(intervals == EXPECTED_INTERVAL_US)
            )

            if signal_valid and timing_valid:
                valid_windows += 1

            elif not signal_valid and not timing_valid:
                invalid_both_windows += 1

            elif not signal_valid:
                invalid_signal_windows += 1

            else:
                invalid_timing_windows += 1

            next_window_start += STRIDE

        # Retain only rows needed for the next overlapping window.
        keep_from = next_window_start - pending_start

        pending_values = combined_values[keep_from:].copy()
        pending_times = combined_times[keep_from:].copy()

        pending_start = next_window_start
        total_rows = global_end

    # Windows shorter than 512 samples at the end are not evaluated.
    possible_windows = (
        (total_rows - WINDOW_SIZE) // STRIDE + 1
        if total_rows >= WINDOW_SIZE else 0
    )

    evaluated_windows = (
        valid_windows
        + invalid_signal_windows
        + invalid_timing_windows
        + invalid_both_windows
    )

    if evaluated_windows != possible_windows:
        raise RuntimeError(
            f"Window accounting mismatch in {file_path.name}: "
            f"expected {possible_windows}, evaluated {evaluated_windows}"
        )

    rejected_windows = (
        invalid_signal_windows
        + invalid_timing_windows
        + invalid_both_windows
    )

    result = {
        "recording_id": recording_id,
        "daily_file": file_path.name,
        "total_samples": total_rows,
        "possible_windows": possible_windows,
        "valid_windows": valid_windows,
        "invalid_signal_only": invalid_signal_windows,
        "invalid_timing_only": invalid_timing_windows,
        "invalid_signal_and_timing": invalid_both_windows,
        "rejected_windows": rejected_windows,
        "valid_window_percentage": (
            100 * valid_windows / possible_windows
            if possible_windows else 0
        ),
        "incomplete_tail_samples": (
            total_rows - (
                (possible_windows - 1) * STRIDE + WINDOW_SIZE
            )
            if possible_windows else total_rows
        ),
    }

    return result


# --------------------------------------------------
# PROCESS ONE RECORDING
# --------------------------------------------------

def process_recording(recording_id):

    folder = RECORDING_ROOT / recording_id

    if not folder.exists():
        raise FileNotFoundError(folder)

    files = sorted(folder.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found: {folder}"
        )

    print(f"\nRecording: {recording_id}")

    daily_results = []

    for file_path in files:

        print(f"  Auditing: {file_path.name}")

        result = process_daily_file(
            file_path,
            recording_id
        )

        daily_results.append(result)

        print(
            f"    Valid: {result['valid_windows']:,} / "
            f"{result['possible_windows']:,}"
        )

    daily_df = pd.DataFrame(daily_results)

    total_possible = int(daily_df["possible_windows"].sum())
    total_valid = int(daily_df["valid_windows"].sum())
    total_rejected = int(daily_df["rejected_windows"].sum())

    summary = {
        "recording_id": recording_id,
        "daily_files": len(files),
        "total_samples": int(daily_df["total_samples"].sum()),
        "possible_windows": total_possible,
        "valid_windows": total_valid,
        "rejected_windows": total_rejected,
        "invalid_signal_only": int(
            daily_df["invalid_signal_only"].sum()
        ),
        "invalid_timing_only": int(
            daily_df["invalid_timing_only"].sum()
        ),
        "invalid_signal_and_timing": int(
            daily_df["invalid_signal_and_timing"].sum()
        ),
        "valid_window_percentage": (
            100 * total_valid / total_possible
            if total_possible else 0
        ),
        "window_accounting_pass": (
            total_valid + total_rejected == total_possible
        ),
    }

    return daily_df, summary


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_daily = []
    all_summaries = []

    for recording_id in CANDIDATES:

        daily_df, summary = process_recording(recording_id)

        all_daily.append(daily_df)
        all_summaries.append(summary)

    daily_output = pd.concat(
        all_daily,
        ignore_index=True
    )

    summary_output = pd.DataFrame(all_summaries)

    daily_output.to_csv(OUTPUT_DAILY, index=False)
    summary_output.to_csv(OUTPUT_SUMMARY, index=False)

    print("\n========== FINAL WINDOW AUDIT ==========")

    print(
        summary_output[
            [
                "recording_id",
                "possible_windows",
                "valid_windows",
                "rejected_windows",
                "valid_window_percentage",
                "window_accounting_pass",
            ]
        ].to_string(index=False)
    )

    print("\nReports saved:")
    print(OUTPUT_DAILY)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
