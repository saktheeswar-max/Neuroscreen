
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

FOLDERS = [
    "13_UnTHYLAN_right_wrist_066532_2023-02-13_2023-02-20",
    "4_UMustRop_left_wrist_M3_2023-02-02",
    "7_EnTenTiO_right_wrist_M3_2023-01-27",
]

def main():

    for folder_name in FOLDERS:

        folder = BASE / folder_name
        files = sorted(folder.glob("*.parquet"))

        if not files:
            print("No Parquet files:", folder_name)
            continue

        file_path = files[0]

        parquet = pq.ParquetFile(file_path)

        print("\n" + "=" * 65)
        print("RECORDING:", folder_name)
        print("FILE:", file_path.name)

        print("\nSCHEMA:")
        print(parquet.schema)

        print("\nARROW SCHEMA:")
        print(parquet.schema_arrow)

        print("\nFILE METADATA:")
        print(parquet.metadata)

        print("\nSCHEMA METADATA:")
        print(parquet.schema_arrow.metadata)

        print("\nCOLUMN STATISTICS:")

        for i in range(parquet.metadata.num_row_groups):

            row_group = parquet.metadata.row_group(i)

            for j in range(row_group.num_columns):

                column = row_group.column(j)

                print(
                    column.path_in_schema,
                    "min =", column.statistics.min
                    if column.statistics else None,
                    "max =", column.statistics.max
                    if column.statistics else None,
                )

            # Only inspect the first row group.
            break


if __name__ == "__main__":
    main()
