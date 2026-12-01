
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset" / "GeneActiv Recordings"
)

OUTPUT = ROOT / "ai" / "multiclass"
OUTPUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 100_000
SAMPLE_RATE = 100
WINDOW_SIZE = 512

rows = []


def inspect_file(path):

    pf = pq.ParquetFile(path)
    schema = {n.lower(): n for n in pf.schema.names}

    required = ["x", "y", "z", "time"]

    if not all(c in schema for c in required):
        return

    total = 0
    complete = 0
    any_missing = 0
    partial_axes = 0

    # Track contiguous missing/valid runs across batch boundaries.
    missing_runs = []
    valid_runs = []

    current_missing = 0
    current_valid = 0

    same_missing_mask = True
    previous_last_time = None
    negative_time_steps = 0
    zero_time_steps = 0

    for batch in pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[schema[c] for c in required]
    ):

        arrays = {}

        for c in ["x", "y", "z"]:
            arr = batch.column(
                batch.schema.get_field_index(schema[c])
            )
            nulls = arr.is_null().to_numpy(zero_copy_only=False)
            vals = arr.to_numpy(zero_copy_only=False).astype(
                np.float64, copy=False
            )
            arrays[c] = nulls | ~np.isfinite(vals)

        xmiss = arrays["x"]
        ymiss = arrays["y"]
        zmiss = arrays["z"]

        same_missing_mask &= (
            np.array_equal(xmiss, ymiss)
            and np.array_equal(ymiss, zmiss)
        )

        missing = xmiss | ymiss | zmiss
        valid = ~missing

        total += len(missing)
        complete += int(valid.sum())
        any_missing += int(missing.sum())

        partial_axes += int(
            np.count_nonzero(
                (xmiss.astype(int) +
                 ymiss.astype(int) +
                 zmiss.astype(int)) == 1
            )
        )

        # Count contiguous runs, preserving state between batches.
        for flag in missing:

            if flag:
                current_missing += 1
                if current_valid:
                    valid_runs.append(current_valid)
                    current_valid = 0
            else:
                current_valid += 1
                if current_missing:
                    missing_runs.append(current_missing)
                    current_missing = 0

        # Check timestamp ordering within and across batches.
        t = batch.column(
            batch.schema.get_field_index(schema["time"])
        ).to_numpy(zero_copy_only=False)

        if len(t):
            diffs = np.diff(t)

            negative_time_steps += int(np.count_nonzero(diffs < 0))
            zero_time_steps += int(np.count_nonzero(diffs == 0))

            if previous_last_time is not None:
                delta = t[0] - previous_last_time
                if delta < 0:
                    negative_time_steps += 1
                elif delta == 0:
                    zero_time_steps += 1

            previous_last_time = t[-1]

    if current_missing:
        missing_runs.append(current_missing)

    if current_valid:
        valid_runs.append(current_valid)

    longest_valid = max(valid_runs, default=0)
    longest_missing = max(missing_runs, default=0)

    rows.append({
        "file": str(path),
        "total_rows": total,
        "complete_rows": complete,
        "missing_rows": any_missing,
        "missing_percentage": (
            100 * any_missing / total if total else 0
        ),
        "partial_axis_rows": partial_axes,
        "xyz_missing_masks_identical": same_missing_mask,
        "longest_valid_run_samples": longest_valid,
        "longest_valid_run_seconds": longest_valid / SAMPLE_RATE,
        "longest_missing_run_samples": longest_missing,
        "longest_missing_run_seconds": longest_missing / SAMPLE_RATE,
        "valid_512_sample_windows_upper_bound": (
            sum(n // WINDOW_SIZE for n in valid_runs)
        ),
        "negative_timestamp_steps": negative_time_steps,
        "duplicate_timestamp_steps": zero_time_steps,
    })


def main():

    files = sorted(DATA_ROOT.rglob("*.parquet"))

    print(f"Found {len(files)} Parquet files")

    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.name}")

        try:
            inspect_file(path)
        except Exception as e:
            print(f"ERROR: {path.name}: {e}")

    df = pd.DataFrame(rows)

    output_file = OUTPUT / "alameda_missing_pattern_report.csv"
    df.to_csv(output_file, index=False)

    print("\nSUMMARY")
    print("Files inspected:", len(df))
    print(
        "Files with identical X/Y/Z missing masks:",
        int(df["xyz_missing_masks_identical"].sum())
    )

    print("\nWORST RECORDINGS")
    print(
        df.sort_values("missing_percentage", ascending=False)[
            [
                "file",
                "missing_percentage",
                "longest_valid_run_seconds",
                "longest_missing_run_seconds",
                "valid_512_sample_windows_upper_bound",
            ]
        ].head(20).to_string(index=False)
    )

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
