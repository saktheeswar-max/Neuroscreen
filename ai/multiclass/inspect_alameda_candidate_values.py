
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

RECORDING_ROOT = (
    ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

CANDIDATES = [
    "2_atRYpONi_right_wrist_M6_2023-05-08",
    "13_UnTHYLAN_right_wrist_066532_2023-02-13_2023-02-20",
    "4_UMustRop_left_wrist_M3_2023-02-02",
    "4_UMustRop_left_wrist_M6_2023-06-14",
    "4_UMustRop_right_wrist_066538_2023-10-06_2023-10-13",
    "7_EnTenTiO_right_wrist_M3_2023-01-27",
    "8_ASKildeC_right_wrist_M3_2023-02-10",
]

print("\n========== PARQUET VALUE INSPECTION ==========")

for folder_name in CANDIDATES:

    folder = RECORDING_ROOT / folder_name
    files = sorted(folder.glob("*.parquet"))

    print("\n" + "=" * 75)
    print("RECORDING:", folder_name)

    if not files:
        print("ERROR: No Parquet files found.")
        continue

    # Inspect first daily file only, using a small batch.
    file_path = files[0]

    parquet = pq.ParquetFile(file_path)

    print("Sample file:", file_path.name)
    print("\nArrow schema:")
    print(parquet.schema_arrow)

    batch = next(
        parquet.iter_batches(
            batch_size=12,
            columns=["x", "y", "z", "T", "time"],
        )
    )

    sample = batch.to_pandas()

    print("\nFirst 12 rows:")
    print(sample.to_string(index=False))

    print("\nColumn data types:")
    print(sample.dtypes.to_string())

    print("\nNull counts in sample:")
    print(sample.isna().sum().to_string())

print("\n========== VALUE INSPECTION COMPLETE ==========")
