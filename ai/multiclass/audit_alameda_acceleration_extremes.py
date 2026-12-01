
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

OUTPUT_EVENTS = (
    OUTPUT_DIR / "alameda_acceleration_extreme_events.csv"
)

OUTPUT_SUMMARY = (
    OUTPUT_DIR / "alameda_acceleration_extreme_summary.csv"
)

RECORDINGS = [
    (
        "UnTHYLAN",
        "13_UnTHYLAN_right_wrist_066532_2023-02-13_2023-02-20",
    ),
    (
        "UMustRop",
        "4_UMustRop_left_wrist_M3_2023-02-02",
    ),
    (
        "EnTenTiO",
        "7_EnTenTiO_right_wrist_M3_2023-01-27",
    ),
]

AXES = ["x", "y", "z"]

BATCH_SIZE = 250_000
LIMIT_G = 8.0
EXPECTED_INTERVAL_US = 10_000


def process_daily_file(file_path, recording_id):

    parquet = pq.ParquetFile(file_path)

    counts = {axis: 0 for axis in AXES}
    finite_counts = {axis: 0 for axis in AXES}

    events = []

    open_events = {axis: None for axis in AXES}

    previous_timestamp = None
    previous_extreme = {axis: False for axis in AXES}

    total_rows = 0

    def close_event(axis):

        event = open_events[axis]

        if event is not None:
            events.append(event)
            open_events[axis] = None

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["x", "y", "z", "time"],
    ):

        n = batch.num_rows

        if n == 0:
            continue

        timestamps = (
            batch.column(
                batch.schema.get_field_index("time")
            )
            .to_numpy(zero_copy_only=False)
            .astype("datetime64[us]")
        )

        if np.isnat(timestamps).any():
            raise ValueError(
                f"Null timestamp in {file_path.name}"
            )

        times_us = timestamps.astype(np.int64)

        if previous_timestamp is not None:
            batch_contiguous = (
                times_us[0] - previous_timestamp
                == EXPECTED_INTERVAL_US
            )
        else:
            batch_contiguous = False

        total_rows += n

        for axis in AXES:

            array = batch.column(
                batch.schema.get_field_index(axis)
            )

            values = array.to_numpy(
                zero_copy_only=False
            ).astype(np.float64)

            finite = np.isfinite(values)

            finite_counts[axis] += int(finite.sum())

            # Strictly greater than 8 g in absolute value.
            extreme = finite & (np.abs(values) > LIMIT_G)

            counts[axis] += int(extreme.sum())

            padded = np.concatenate((
                np.array([False]),
                extreme,
                np.array([False]),
            ))

            changes = np.diff(padded.astype(np.int8))

            starts = np.flatnonzero(changes == 1)
            ends = np.flatnonzero(changes == -1)

            continues = (
                open_events[axis] is not None
                and previous_extreme[axis]
                and bool(extreme[0])
                and batch_contiguous
            )

            if open_events[axis] is not None and not continues:
                close_event(axis)

            for start, end in zip(starts, ends):

                start = int(start)
                end = int(end)

                segment = values[start:end]

                if start == 0 and continues:

                    event = open_events[axis]

                    event["end_timestamp"] = timestamps[end - 1]
                    event["sample_count"] += len(segment)

                    event["minimum_value"] = min(
                        event["minimum_value"],
                        float(segment.min()),
                    )

                    event["maximum_value"] = max(
                        event["maximum_value"],
                        float(segment.max()),
                    )

                    event["maximum_absolute_value"] = max(
                        event["maximum_absolute_value"],
                        float(np.abs(segment).max()),
                    )

                else:

                    if open_events[axis] is not None:
                        close_event(axis)

                    open_events[axis] = {
                        "recording_id": recording_id,
                        "daily_file": file_path.name,
                        "axis": axis,
                        "start_timestamp": timestamps[start],
                        "end_timestamp": timestamps[end - 1],
                        "sample_count": len(segment),
                        "minimum_value": float(segment.min()),
                        "maximum_value": float(segment.max()),
                        "maximum_absolute_value": float(
                            np.abs(segment).max()
                        ),
                    }

                if end < n:
                    close_event(axis)

            previous_extreme[axis] = bool(extreme[-1])

        previous_timestamp = int(times_us[-1])

    for axis in AXES:
        close_event(axis)

    summary_rows = []

    for axis in AXES:

        summary_rows.append({
            "recording_id": recording_id,
            "daily_file": file_path.name,
            "axis": axis,
            "total_samples": total_rows,
            "finite_samples": finite_counts[axis],
            "extreme_samples_abs_gt_8": counts[axis],
            "extreme_percentage": (
                100 * counts[axis] / finite_counts[axis]
                if finite_counts[axis] else 0
            ),
            "extreme_events": sum(
                1 for event in events
                if event["axis"] == axis
            ),
        })

    return events, summary_rows


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_events = []
    all_summary = []

    for recording_id, folder_name in RECORDINGS:

        folder = RECORDING_ROOT / folder_name

        if not folder.exists():
            raise FileNotFoundError(folder)

        files = sorted(folder.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(
                f"No Parquet files in {folder}"
            )

        print(f"\nRecording: {recording_id}")

        for file_path in files:

            print("  Scanning:", file_path.name)

            events, summary = process_daily_file(
                file_path,
                recording_id,
            )

            all_events.extend(events)
            all_summary.extend(summary)

    events_df = pd.DataFrame(all_events)
    summary_df = pd.DataFrame(all_summary)

    events_df.to_csv(OUTPUT_EVENTS, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    print("\n========== EXTREME VALUE SUMMARY ==========")

    if not summary_df.empty:
        print(
            summary_df.groupby(
                ["recording_id", "axis"]
            )[
                [
                    "finite_samples",
                    "extreme_samples_abs_gt_8",
                    "extreme_events",
                ]
            ].sum().to_string()
        )

    print("\nReports saved:")
    print(OUTPUT_EVENTS)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
