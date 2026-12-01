
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
)

recording_root = BASE / "GeneActiv Recordings"

print("=" * 65)
print("PARKINSON'S ALAMEDA - SIGNAL QUALITY CHECK")
print("=" * 65)

# Inspect metadata and participant identifiers
metadata_files = list(recording_root.rglob("*_meta.json"))
metadata_rows = []

for file in metadata_files:
    try:
        with file.open("r", encoding="utf-8-sig") as f:
            meta = json.load(f)

        metadata_rows.append({
            "patient_id": meta.get("patient_id"),
            "sample_rate": meta.get("SampleRate"),
            "device": meta.get("Device"),
            "read_ok": meta.get("ReadOK"),
            "read_errors": meta.get("ReadErrors"),
            "calib_ok": meta.get("CalibOK"),
            "filename": str(file.parent.relative_to(recording_root)),
        })
    except Exception as exc:
        print("Metadata error:", file.name, exc)

metadata = pd.DataFrame(metadata_rows)

print("\nMETADATA SUMMARY")
print("Metadata files:", len(metadata))
if not metadata.empty:
    print("Unique patient IDs:", metadata["patient_id"].nunique())
    print("Patient IDs:", sorted(metadata["patient_id"].dropna().unique()))
    print("\nSample rates:")
    print(metadata["sample_rate"].value_counts(dropna=False))
    print("\nRead status:")
    print(metadata["read_ok"].value_counts(dropna=False))
    print("\nCalibration status:")
    print(metadata["calib_ok"].value_counts(dropna=False))

# Inspect only a few Parquet files, using bounded batches.
parquet_files = sorted(recording_root.rglob("*.parquet"))

print("\nPARQUET FILE COUNT:", len(parquet_files))

for file in parquet_files[:5]:
    print("\n" + "-" * 65)
    print("FILE:", file.name)

    try:
        pf = pq.ParquetFile(file)
        print("Rows:", pf.metadata.num_rows)
        print("Schema:", pf.schema_arrow)

        valid_rows = 0
        invalid_rows = 0
        inspected_rows = 0
        first_valid_sample = None

        for batch in pf.iter_batches(
            batch_size=100_000,
            columns=["x", "y", "z", "T", "time"]
        ):
            df = batch.to_pandas()
            inspected_rows += len(df)

            axes = df[["x", "y", "z"]].to_numpy(
                dtype=np.float64
            )

            finite = np.isfinite(axes).all(axis=1)

            valid_rows += int(finite.sum())
            invalid_rows += int((~finite).sum())

            if first_valid_sample is None and finite.any():
                first_valid_sample = df.loc[finite].head(3)

            # Stop after inspecting at most 500,000 rows.
            if inspected_rows >= 500_000:
                break

        print("Rows inspected:", inspected_rows)
        print("Rows with finite XYZ:", valid_rows)
        print("Rows with invalid XYZ:", invalid_rows)

        if first_valid_sample is not None:
            print("\nFirst valid samples:")
            print(first_valid_sample.to_string(index=False))
        else:
            print("\nNo valid XYZ samples found in inspected batches.")

    except Exception as exc:
        print("Parquet inspection error:", exc)

# Save metadata inventory for later clinical matching.
output = ROOT / "ai" / "multiclass" / "parkinson_metadata_inventory.csv"
metadata.to_csv(output, index=False)

print("\nMetadata inventory saved to:", output)
print("\nQUALITY CHECK COMPLETED")
