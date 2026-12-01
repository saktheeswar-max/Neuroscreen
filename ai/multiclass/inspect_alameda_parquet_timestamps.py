
import json
from pathlib import Path

import pyarrow.parquet as pq
import pandas as pd


ROOT = Path(
    "data/external/parkinsons_alameda/extracted/"
    "PD GeneActiv Dataset/GeneActiv Recordings"
)

TARGET_PATIENTS = {
    "unthylan",
    "steravel",
    "aviverep",
    "umustrop",
    "raircica",
    "atryponi",
}


def inspect_time_column(parquet_path):
    pf = pq.ParquetFile(parquet_path)
    columns = pf.schema.names

    time_column = next(
        (c for c in ["time", "T", "timestamp", "Timestamp"]
         if c in columns),
        None
    )

    if time_column is None:
        return {
            "time_column": None,
            "minimum": None,
            "maximum": None,
            "rows": pf.metadata.num_rows,
        }

    values = []

    for batch in pf.iter_batches(
        columns=[time_column],
        batch_size=100_000
    ):
        column = batch.column(0).to_pylist()
        values.extend(v for v in column if v is not None)

    if not values:
        minimum = maximum = None
    else:
        minimum = min(values)
        maximum = max(values)

    return {
        "time_column": time_column,
        "minimum": minimum,
        "maximum": maximum,
        "rows": pf.metadata.num_rows,
    }


def main():
    metadata_files = list(ROOT.rglob("*_meta.json"))

    print("=" * 90)
    print("ALAMEDA PARQUET TIMESTAMP INSPECTION")
    print("=" * 90)

    inspected = 0

    for metadata_path in metadata_files:
        try:
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

            patient_id = str(
                metadata.get("patient_id", "")
            ).strip()

            if patient_id.casefold() not in TARGET_PATIENTS:
                continue

            print("\n" + "-" * 90)
            print("PATIENT:", patient_id)
            print("FOLDER:", metadata_path.parent.name)
            print("METADATA START:", metadata.get("StartTime"))
            print("METADATA END:", metadata.get("EndTime"))
            print("CALIBRATION:", metadata.get("CalibOK"))

            parquet_files = sorted(
                metadata_path.parent.rglob("*.parquet")
            )

            if not parquet_files:
                print("NO PARQUET FILES FOUND IN THIS RECORDING FOLDER")
                continue

            for parquet_path in parquet_files:
                result = inspect_time_column(parquet_path)

                print("\nParquet:", parquet_path.name)
                print("Rows:", result["rows"])
                print("Time column:", result["time_column"])
                print("First/Minimum:", result["minimum"])
                print("Last/Maximum:", result["maximum"])

                inspected += 1

        except Exception as exc:
            print("\nERROR:", metadata_path)
            print(exc)

    print("\n" + "=" * 90)
    print("PARQUET FILES INSPECTED:", inspected)
    print("=" * 90)


if __name__ == "__main__":
    main()
