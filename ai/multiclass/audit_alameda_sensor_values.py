
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
)

OUTPUT_DIR = PROJECT_ROOT / "ai" / "multiclass"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "alameda_sensor_quality_report.csv"
ANOMALY_PATH = OUTPUT_DIR / "alameda_sensor_anomalies.csv"
SAMPLE_PATH = OUTPUT_DIR / "alameda_sensor_sample_statistics.csv"

CHANNELS = ["x", "y", "z"]
BATCH_SIZE = 100_000
SAMPLE_LIMIT_PER_FILE = 1000

# --------------------------------------------------
# HELPER
# --------------------------------------------------

def get_channel_names(schema_names):
    lookup = {name.lower(): name for name in schema_names}
    missing = [c for c in CHANNELS if c not in lookup]

    if missing:
        return None

    return {c: lookup[c] for c in CHANNELS}


def create_stats():
    return {
        "count": 0,
        "null_count": 0,
        "nonfinite_count": 0,
        "minimum": np.inf,
        "maximum": -np.inf,
        "sum": 0.0,
        "sum_squares": 0.0,
        "sample": []
    }


# --------------------------------------------------
# AUDIT ONE PARQUET FILE
# --------------------------------------------------

def audit_file(file_path):

    parquet_file = pq.ParquetFile(file_path)
    channel_columns = get_channel_names(
        parquet_file.schema.names
    )

    if channel_columns is None:
        return [], [{
            "file": str(file_path),
            "issue": "Missing one or more XYZ columns"
        }]

    stats = {
        channel: create_stats()
        for channel in CHANNELS
    }

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=list(channel_columns.values())
    ):

        for channel in CHANNELS:

            column_name = channel_columns[channel]
            arrow_array = batch.column(
                batch.schema.get_field_index(column_name)
            )

            channel_stats = stats[channel]

            channel_stats["null_count"] += arrow_array.null_count

            values = arrow_array.to_numpy(
                zero_copy_only=False
            ).astype(np.float64, copy=False)

            finite_mask = np.isfinite(values)
            finite_values = values[finite_mask]

            channel_stats["nonfinite_count"] += int(
                np.count_nonzero(~finite_mask)
            )

            if len(finite_values) == 0:
                continue

            channel_stats["count"] += len(finite_values)

            channel_stats["minimum"] = min(
                channel_stats["minimum"],
                float(np.min(finite_values))
            )

            channel_stats["maximum"] = max(
                channel_stats["maximum"],
                float(np.max(finite_values))
            )

            channel_stats["sum"] += float(
                np.sum(finite_values, dtype=np.float64)
            )

            channel_stats["sum_squares"] += float(
                np.sum(
                    finite_values * finite_values,
                    dtype=np.float64
                )
            )

            # Keep only a small initial sample per file.
            remaining = (
                SAMPLE_LIMIT_PER_FILE
                - len(channel_stats["sample"])
            )

            if remaining > 0:
                channel_stats["sample"].extend(
                    finite_values[:remaining].tolist()
                )

    rows = []
    anomalies = []

    for channel in CHANNELS:

        s = stats[channel]
        count = s["count"]

        if count == 0:
            mean = np.nan
            std = np.nan
            minimum = np.nan
            maximum = np.nan
        else:
            mean = s["sum"] / count

            variance = (
                s["sum_squares"] / count
                - mean * mean
            )

            std = np.sqrt(max(variance, 0.0))

            minimum = s["minimum"]
            maximum = s["maximum"]

        sample = np.asarray(s["sample"], dtype=np.float64)

        if len(sample) > 0:
            p01, p50, p99 = np.percentile(
                sample, [1, 50, 99]
            )
        else:
            p01 = p50 = p99 = np.nan

        constant_channel = (
            count > 0 and minimum == maximum
        )

        row = {
            "file": str(file_path),
            "channel": channel,
            "finite_count": count,
            "null_count": s["null_count"],
            "nonfinite_count": s["nonfinite_count"],
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
            "std": std,
            "sample_p01": p01,
            "sample_median": p50,
            "sample_p99": p99,
            "sample_size": len(sample),
            "constant_channel": constant_channel
        }

        rows.append(row)

        if s["null_count"] > 0:
            anomalies.append({
                "file": str(file_path),
                "channel": channel,
                "issue": "Null sensor values",
                "count": s["null_count"]
            })

        if s["nonfinite_count"] > 0:
            anomalies.append({
                "file": str(file_path),
                "channel": channel,
                "issue": "Non-finite sensor values",
                "count": s["nonfinite_count"]
            })

        if constant_channel:
            anomalies.append({
                "file": str(file_path),
                "channel": channel,
                "issue": "Constant sensor channel",
                "count": count
            })

    return rows, anomalies


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("ALAMEDA PARKINSON'S SENSOR VALUE QUALITY AUDIT")
    print("=" * 65)

    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_ROOT}"
        )

    parquet_files = sorted(DATA_ROOT.rglob("*.parquet"))

    print(f"\nDataset folder: {DATA_ROOT}")
    print(f"Parquet files found: {len(parquet_files)}")

    if not parquet_files:
        print("No Parquet files found.")
        return

    all_rows = []
    all_anomalies = []

    for index, file_path in enumerate(parquet_files, start=1):

        print(
            f"\n[{index}/{len(parquet_files)}] "
            f"Auditing: {file_path.name}"
        )

        try:
            rows, anomalies = audit_file(file_path)

            all_rows.extend(rows)
            all_anomalies.extend(anomalies)

            print("  Completed successfully.")

        except Exception as error:
            print(f"  ERROR: {error}")

            all_anomalies.append({
                "file": str(file_path),
                "channel": "ALL",
                "issue": f"File processing error: {error}",
                "count": None
            })

    report = pd.DataFrame(all_rows)
    anomaly_report = pd.DataFrame(all_anomalies)

    report.to_csv(REPORT_PATH, index=False)
    anomaly_report.to_csv(ANOMALY_PATH, index=False)

    if not report.empty:

        sample_summary = (
            report.groupby("channel")
            .agg(
                total_finite_values=("finite_count", "sum"),
                total_null_values=("null_count", "sum"),
                total_nonfinite_values=("nonfinite_count", "sum"),
                lowest_value=("minimum", "min"),
                highest_value=("maximum", "max"),
                average_of_file_means=("mean", "mean"),
                constant_file_count=("constant_channel", "sum")
            )
            .reset_index()
        )

        sample_summary.to_csv(
            SAMPLE_PATH,
            index=False
        )

    print("\n" + "=" * 65)
    print("AUDIT COMPLETED")
    print("=" * 65)

    print(f"Files processed: {len(parquet_files)}")
    print(f"Channel records: {len(report)}")
    print(f"Anomalies reported: {len(anomaly_report)}")

    print("\nReports saved:")
    print(REPORT_PATH)
    print(ANOMALY_PATH)
    print(SAMPLE_PATH)

    print("\nIMPORTANT:")
    print(
        "Percentiles are approximate: they use the first "
        f"{SAMPLE_LIMIT_PER_FILE} finite values per file."
    )
    print(
        "Statistical extremes are not automatically treated "
        "as sensor errors."
    )
    print(
        "Sensor units and physical plausibility still need "
        "verification from the dataset documentation."
    )


if __name__ == "__main__":
    main()
