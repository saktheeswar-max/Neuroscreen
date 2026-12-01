
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

RECORDINGS = [
    (
        "UnTHYLAN",
        "13_UnTHYLAN_right_wrist_066532_2023-02-13_2023-02-20",
        "UnTHYLAN_meta.json",
        "UnTHYLAN_data_2023-02-13.parquet",
    ),
    (
        "UMustRop",
        "4_UMustRop_left_wrist_M3_2023-02-02",
        "UMustRop_meta.json",
        "UMustRop_data_2023-01-24.parquet",
    ),
    (
        "EnTenTiO",
        "7_EnTenTiO_right_wrist_M3_2023-01-27",
        "EnTenTiO_meta.json",
        "EnTenTiO_data_2023-01-19.parquet",
    ),
]

OUTPUT = (
    ROOT / "docs" / "dataset_audit" / "alameda"
    / "alameda_acceleration_scale_inspection.csv"
)


def inspect_recording(name, folder_name, metadata_name, parquet_name):

    folder = BASE / folder_name

    with open(folder / metadata_name, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    parquet = pq.ParquetFile(folder / parquet_name)

    batch = next(
        parquet.iter_batches(
            batch_size=1_000_000,
            columns=["x", "y", "z"],
        )
    )

    rows = []

    for axis in ["x", "y", "z"]:

        values = batch.column(
            batch.schema.get_field_index(axis)
        ).to_numpy(zero_copy_only=False)

        values = values[np.isfinite(values)].astype(np.float64)

        rows.append({
            "recording": name,
            "axis": axis,
            "sample_count": len(values),
            "minimum": np.min(values),
            "maximum": np.max(values),
            "mean": np.mean(values),
            "std": np.std(values),
            "below_minus_8g": np.sum(values < -8),
            "above_plus_8g": np.sum(values > 8),
            "abs_above_8g": np.sum(np.abs(values) > 8),
            "abs_above_8_5g": np.sum(np.abs(values) > 8.5),
        })

    print(f"\n{name}")
    print("Device:", metadata.get("Device"))
    print("Device ID:", metadata.get("DeviceID"))
    print("Sample rate:", metadata.get("SampleRate"))
    print("Calibration OK:", metadata.get("CalibOK"))
    print("Calibration error before:", metadata.get("CalibErrorBefore(mg)"))
    print("Calibration error after:", metadata.get("CalibErrorAfter(mg)"))

    for axis in ["x", "y", "z"]:
        print(f"{axis} intercept:", metadata.get(f"Calib{axis}Intercept"))
        print(f"{axis} slope:", metadata.get(f"Calib{axis}Slope"))

    return rows


def main():

    all_rows = []

    for recording in RECORDINGS:
        all_rows.extend(inspect_recording(*recording))

    df = pd.DataFrame(all_rows)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("\n========== ACCELERATION SCALE INSPECTION ==========")
    print(df.to_string(index=False))

    print("\nReport saved:", OUTPUT)


if __name__ == "__main__":
    main()
