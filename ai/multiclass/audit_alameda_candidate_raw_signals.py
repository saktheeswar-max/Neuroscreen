
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RECORDING_ROOT = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

OUTPUT_DIR = ROOT / "docs" / "dataset_audit" / "alameda"

RECORDING_OUTPUT = OUTPUT_DIR / "alameda_candidate_signal_quality.csv"
DAILY_OUTPUT = OUTPUT_DIR / "alameda_candidate_daily_quality.csv"
INTERVAL_OUTPUT = OUTPUT_DIR / "alameda_candidate_sampling_intervals.csv"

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

AXES = ["x", "y", "z"]
ALL_COLUMNS = ["x", "y", "z", "T", "time"]

# 100 Hz corresponds to 10,000 microseconds.
# This is a descriptive interval band, not a clinical pass/fail threshold.
EXPECTED_INTERVAL_US = 10_000
INTERVAL_TOLERANCE_US = 2_000


# ============================================================
# HELPERS
# ============================================================

def timestamp_array(batch):
    """Extract timestamp field as datetime64[us]."""

    index = batch.schema.get_field_index("time")

    if index < 0:
        raise ValueError("Parquet batch does not contain 'time'.")

    values = batch.column(index).to_numpy(
        zero_copy_only=False
    )

    return values.astype("datetime64[us]")


def update_axis_stats(state, values):
    """Update streaming numeric statistics for one sensor axis."""

    values = np.asarray(values, dtype=np.float64)

    finite_mask = np.isfinite(values)
    finite = values[finite_mask]

    state["total_values"] += int(values.size)
    state["nonfinite_values"] += int((~finite_mask).sum())

    if finite.size == 0:
        return

    state["finite_values"] += int(finite.size)
    state["sum"] += float(finite.sum(dtype=np.float64))
    state["sum_squares"] += float(
        np.square(finite).sum(dtype=np.float64)
    )

    state["minimum"] = min(
        state["minimum"], float(finite.min())
    )

    state["maximum"] = max(
        state["maximum"], float(finite.max())
    )


def new_axis_state():
    return {
        "total_values": 0,
        "finite_values": 0,
        "nonfinite_values": 0,
        "sum": 0.0,
        "sum_squares": 0.0,
        "minimum": float("inf"),
        "maximum": float("-inf"),
        "consecutive_equal_pairs": 0,
        "longest_exact_repeat_run": 0,
        "_previous_value": None,
        "_current_repeat_run": 0,
    }


def update_exact_repeats(state, values):
    """
    Count exact consecutive equal finite values.

    This is a descriptive diagnostic. Repeated values alone do not
    establish sensor malfunction.
    """

    values = np.asarray(values, dtype=np.float64)

    for value in values:
        if not np.isfinite(value):
            state["_previous_value"] = None
            state["_current_repeat_run"] = 0
            continue

        previous = state["_previous_value"]

        if previous is not None and value == previous:
            state["consecutive_equal_pairs"] += 1
            state["_current_repeat_run"] += 1
        else:
            state["_current_repeat_run"] = 1

        state["longest_exact_repeat_run"] = max(
            state["longest_exact_repeat_run"],
            state["_current_repeat_run"],
        )

        state["_previous_value"] = float(value)


def finalize_axis(state):
    finite_count = state["finite_values"]

    if finite_count:
        mean = state["sum"] / finite_count
        variance = max(
            0.0,
            state["sum_squares"] / finite_count - mean * mean,
        )
        std = float(np.sqrt(variance))
    else:
        mean = np.nan
        std = np.nan

    return {
        "total_values": state["total_values"],
        "finite_values": finite_count,
        "nonfinite_values": state["nonfinite_values"],
        "mean": mean,
        "std": std,
        "minimum": (
            state["minimum"] if finite_count else np.nan
        ),
        "maximum": (
            state["maximum"] if finite_count else np.nan
        ),
        "consecutive_equal_pairs": state["consecutive_equal_pairs"],
        "longest_exact_repeat_run": state["longest_exact_repeat_run"],
    }


def new_interval_state():
    return {
        "interval_count": 0,
        "nonpositive_intervals": 0,
        "within_expected_band": 0,
        "below_expected_band": 0,
        "above_expected_band": 0,
        "minimum_us": None,
        "maximum_us": None,
        "sum_us": 0,
        "previous_timestamp": None,
    }


def update_intervals(state, timestamps):
    """Update timestamp interval statistics across batches."""

    timestamps = np.asarray(timestamps).astype("datetime64[us]")
    timestamps_us = timestamps.astype(np.int64)

    if timestamps_us.size == 0:
        return

    previous = state["previous_timestamp"]

    if previous is not None:
        deltas = np.diff(
            np.concatenate((
                np.array([previous], dtype=np.int64),
                timestamps_us,
            ))
        )
    else:
        deltas = np.diff(timestamps_us)

    if deltas.size:
        state["interval_count"] += int(deltas.size)
        state["nonpositive_intervals"] += int((deltas <= 0).sum())

        lower = EXPECTED_INTERVAL_US - INTERVAL_TOLERANCE_US
        upper = EXPECTED_INTERVAL_US + INTERVAL_TOLERANCE_US

        state["within_expected_band"] += int(
            ((deltas >= lower) & (deltas <= upper)).sum()
        )
        state["below_expected_band"] += int(
            (deltas < lower).sum()
        )
        state["above_expected_band"] += int(
            (deltas > upper).sum()
        )

        state["sum_us"] += int(deltas.sum(dtype=np.int64))

        current_min = int(deltas.min())
        current_max = int(deltas.max())

        state["minimum_us"] = (
            current_min if state["minimum_us"] is None
            else min(state["minimum_us"], current_min)
        )

        state["maximum_us"] = (
            current_max if state["maximum_us"] is None
            else max(state["maximum_us"], current_max)
        )

    state["previous_timestamp"] = int(timestamps_us[-1])


def finalize_intervals(state):
    count = state["interval_count"]

    return {
        "interval_count": count,
        "nonpositive_intervals": state["nonpositive_intervals"],
        "within_expected_band_count": state["within_expected_band"],
        "below_expected_band_count": state["below_expected_band"],
        "above_expected_band_count": state["above_expected_band"],
        "mean_interval_us": (
            state["sum_us"] / count if count else np.nan
        ),
        "minimum_interval_us": state["minimum_us"],
        "maximum_interval_us": state["maximum_us"],
        "expected_interval_us": EXPECTED_INTERVAL_US,
        "expected_band_lower_us": (
            EXPECTED_INTERVAL_US - INTERVAL_TOLERANCE_US
        ),
        "expected_band_upper_us": (
            EXPECTED_INTERVAL_US + INTERVAL_TOLERANCE_US
        ),
    }


# ============================================================
# MAIN STREAMING AUDIT
# ============================================================

def audit_recording(folder_name):

    folder = RECORDING_ROOT / folder_name

    if not folder.exists():
        raise FileNotFoundError(
            f"Recording folder not found: {folder}"
        )

    files = sorted(folder.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {folder}"
        )

    print("\n" + "=" * 75)
    print("AUDITING:", folder_name)
    print("Daily files:", len(files))

    recording_axes = {
        axis: new_axis_state()
        for axis in AXES
    }

    recording_temperature = new_axis_state()
    recording_intervals = new_interval_state()

    recording_rows = 0
    recording_null_counts = {
        col: 0 for col in ["x", "y", "z", "T", "time"]
    }

    recording_first_time = None
    recording_last_time = None

    daily_results = []
    daily_interval_results = []

    for file_number, file_path in enumerate(files, start=1):

        print(
            f"[{file_number}/{len(files)}] "
            f"Processing {file_path.name}"
        )

        parquet = pq.ParquetFile(file_path)

        missing_columns = [
            col for col in ALL_COLUMNS
            if col not in parquet.schema_arrow.names
        ]

        if missing_columns:
            raise ValueError(
                f"{file_path.name} missing columns: "
                f"{missing_columns}"
            )

        daily_axes = {
            axis: new_axis_state()
            for axis in AXES
        }

        daily_temperature = new_axis_state()
        daily_intervals = new_interval_state()

        daily_rows = 0
        daily_null_counts = {
            col: 0 for col in ["x", "y", "z", "T", "time"]
        }

        daily_first_time = None
        daily_last_time = None

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=ALL_COLUMNS,
        ):

            daily_rows += batch.num_rows
            recording_rows += batch.num_rows

            # Arrow null counts are separate from floating NaN/Inf.
            for col in ["x", "y", "z", "T", "time"]:
                array = batch.column(
                    batch.schema.get_field_index(col)
                )
                null_count = array.null_count

                daily_null_counts[col] += null_count
                recording_null_counts[col] += null_count

            for axis in AXES:

                values = batch.column(
                    batch.schema.get_field_index(axis)
                ).to_numpy(zero_copy_only=False)

                update_axis_stats(daily_axes[axis], values)
                update_axis_stats(recording_axes[axis], values)

                update_exact_repeats(daily_axes[axis], values)
                update_exact_repeats(recording_axes[axis], values)

            temp_values = batch.column(
                batch.schema.get_field_index("T")
            ).to_numpy(zero_copy_only=False)

            update_axis_stats(
                daily_temperature, temp_values
            )
            update_axis_stats(
                recording_temperature, temp_values
            )

            timestamps = timestamp_array(batch)

            if timestamps.size:

                valid_timestamps = ~np.isnat(timestamps)

                if not valid_timestamps.all():
                    raise ValueError(
                        f"Null timestamps encountered in {file_path.name}"
                    )

                first = timestamps[0]
                last = timestamps[-1]

                if daily_first_time is None:
                    daily_first_time = first

                daily_last_time = last

                if recording_first_time is None:
                    recording_first_time = first

                recording_last_time = last

                update_intervals(
                    daily_intervals, timestamps
                )

                update_intervals(
                    recording_intervals, timestamps
                )

        # Daily summary
        daily_row = {
            "recording_id": folder_name,
            "daily_file": file_path.name,
            "rows": daily_rows,
            "first_timestamp": daily_first_time,
            "last_timestamp": daily_last_time,
        }

        for col, count in daily_null_counts.items():
            daily_row[f"{col}_arrow_nulls"] = count

        for axis in AXES:
            metrics = finalize_axis(daily_axes[axis])

            for key, value in metrics.items():
                daily_row[f"{axis}_{key}"] = value

        temp_metrics = finalize_axis(daily_temperature)

        for key, value in temp_metrics.items():
            daily_row[f"T_{key}"] = value

        interval_metrics = finalize_intervals(daily_intervals)

        for key, value in interval_metrics.items():
            daily_row[key] = value

        daily_results.append(daily_row)

        print(
            f"  Rows: {daily_rows:,} | "
            f"Intervals: {daily_intervals['interval_count']:,} | "
            f"Nonpositive intervals: "
            f"{daily_intervals['nonpositive_intervals']:,}"
        )

    # Recording summary
    row = {
        "recording_id": folder_name,
        "daily_files": len(files),
        "total_rows": recording_rows,
        "first_timestamp": recording_first_time,
        "last_timestamp": recording_last_time,
    }

    for col, count in recording_null_counts.items():
        row[f"{col}_arrow_nulls"] = count

    for axis in AXES:
        metrics = finalize_axis(recording_axes[axis])

        for key, value in metrics.items():
            row[f"{axis}_{key}"] = value

    temp_metrics = finalize_axis(recording_temperature)

    for key, value in temp_metrics.items():
        row[f"T_{key}"] = value

    interval_metrics = finalize_intervals(recording_intervals)

    for key, value in interval_metrics.items():
        row[key] = value

    # Percentage of non-finite values, including NaN and infinity.
    for axis in AXES:
        total = recording_axes[axis]["total_values"]
        bad = recording_axes[axis]["nonfinite_values"]

        row[f"{axis}_nonfinite_percentage"] = (
            100.0 * bad / total if total else np.nan
        )

    row["timestamp_duration_hours"] = (
        (recording_last_time - recording_first_time)
        / np.timedelta64(1, "h")
        if recording_first_time is not None
        else np.nan
    )

    return row, daily_results


# ============================================================
# RUN ALL CANDIDATES
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    recording_results = []
    all_daily_results = []

    for folder_name in CANDIDATES:

        recording_row, daily_rows = audit_recording(folder_name)

        recording_results.append(recording_row)
        all_daily_results.extend(daily_rows)

    recording_df = pd.DataFrame(recording_results)
    daily_df = pd.DataFrame(all_daily_results)

    recording_df.to_csv(
        RECORDING_OUTPUT,
        index=False,
    )

    daily_df.to_csv(
        DAILY_OUTPUT,
        index=False,
    )

    # Compact sampling-interval report.
    interval_columns = [
        "recording_id",
        "daily_files",
        "total_rows",
        "interval_count",
        "nonpositive_intervals",
        "within_expected_band_count",
        "below_expected_band_count",
        "above_expected_band_count",
        "mean_interval_us",
        "minimum_interval_us",
        "maximum_interval_us",
        "expected_interval_us",
        "expected_band_lower_us",
        "expected_band_upper_us",
    ]

    interval_df = recording_df[interval_columns].copy()

    interval_df.to_csv(
        INTERVAL_OUTPUT,
        index=False,
    )

    print("\n" + "=" * 75)
    print("ALAMEDA CANDIDATE RAW SIGNAL AUDIT COMPLETED")

    print("\nRecording summary:")
    print(
        recording_df[
            [
                "recording_id",
                "total_rows",
                "timestamp_duration_hours",
                "nonpositive_intervals",
            ]
        ].to_string(index=False)
    )

    print("\nReports saved:")
    print(RECORDING_OUTPUT)
    print(DAILY_OUTPUT)
    print(INTERVAL_OUTPUT)


if __name__ == "__main__":
    main()
