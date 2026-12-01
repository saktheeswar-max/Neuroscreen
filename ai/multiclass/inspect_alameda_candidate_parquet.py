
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

print("\n========== ALAMEDA PARQUET SCHEMA INSPECTION ==========")

for folder_name in CANDIDATES:

    folder = RECORDING_ROOT / folder_name

    print("\n" + "=" * 75)
    print("RECORDING:", folder_name)

    if not folder.exists():
        print("ERROR: Recording folder not found.")
        continue

    files = sorted(folder.rglob("*.parquet"))

    print("Parquet files:", len(files))

    if not files:
        print("ERROR: No Parquet files found.")
        continue

    total_rows = 0

    for file_path in files:

        parquet = pq.ParquetFile(file_path)
        metadata = parquet.metadata

        total_rows += metadata.num_rows

        print("\nFile:", file_path.name)
        print("Rows:", metadata.num_rows)
        print("Row groups:", metadata.num_row_groups)
        print("Columns:", parquet.schema_arrow.names)

    print("\nTOTAL ROWS:", total_rows)

print("\n========== INSPECTION COMPLETED ==========")
