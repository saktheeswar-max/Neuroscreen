
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
)

OUTPUT = PROJECT_ROOT / "ai" / "multiclass"
OUTPUT.mkdir(parents=True, exist_ok=True)

CHANNELS = ["x", "y", "z"]
BATCH_SIZE = 100_000


def audit_file(path):

    parquet = pq.ParquetFile(path)
    names = {name.lower(): name for name in parquet.schema.names}

    if not all(c in names for c in CHANNELS):
        return []

    stats = {
        c: {
            "rows": 0,
            "nulls": 0,
            "nonfinite_nonnull": 0,
            "finite": 0,
        }
        for c in CHANNELS
    }

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[names[c] for c in CHANNELS]
    ):

        for channel in CHANNELS:

            arr = batch.column(
                batch.schema.get_field_index(names[channel])
            )

            null_mask = arr.is_null().to_numpy(
                zero_copy_only=False
            )

            values = arr.to_numpy(
                zero_copy_only=False
            ).astype(np.float64, copy=False)

            finite_mask = np.isfinite(values)

            stats[channel]["rows"] += len(values)
            stats[channel]["nulls"] += int(null_mask.sum())

            # Count only non-null NaN or infinity values.
            stats[channel]["nonfinite_nonnull"] += int(
                np.count_nonzero(~finite_mask & ~null_mask)
            )

            stats[channel]["finite"] += int(
                np.count_nonzero(finite_mask & ~null_mask)
            )

    rows = []

    for channel, values in stats.items():

        total = values["rows"]

        rows.append({
            "file": str(path),
            "channel": channel,
            "total_rows": total,
            "finite_values": values["finite"],
            "arrow_nulls": values["nulls"],
            "nonfinite_nonnull": values["nonfinite_nonnull"],
            "missing_percentage": (
                100 * values["nulls"] / total
                if total else 0
            ),
        })

    return rows


def main():

    files = sorted(DATA_ROOT.rglob("*.parquet"))

    print(f"Found {len(files)} Parquet files")

    results = []

    for i, path in enumerate(files, 1):

        print(f"[{i}/{len(files)}] {path.name}")

        try:
            results.extend(audit_file(path))
        except Exception as error:
            print(f"ERROR: {error}")

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "alameda_missing_value_audit.csv",
        index=False
    )

    if report.empty:
        print("No valid reports generated.")
        return

    summary = (
        report.groupby("channel")
        .agg({
            "total_rows": "sum",
            "finite_values": "sum",
            "arrow_nulls": "sum",
            "nonfinite_nonnull": "sum",
        })
    )

    summary["missing_percentage"] = (
        100 * summary["arrow_nulls"]
        / summary["total_rows"]
    )

    print("\nCHANNEL SUMMARY")
    print(summary.to_string())

    print("\nFILES WITH MISSING VALUES")

    affected = report[report["arrow_nulls"] > 0]

    print(
        affected[
            ["file", "channel", "arrow_nulls", "missing_percentage"]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(OUTPUT / "alameda_missing_value_audit.csv")


if __name__ == "__main__":
    main()
