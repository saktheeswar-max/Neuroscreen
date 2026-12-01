
from pathlib import Path
import json
import pandas as pd
import scipy.io
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"


def inspect_mat_files():
    print("\n" + "=" * 65)
    print("ESSENTIAL TREMOR - MATLAB FILES")
    print("=" * 65)

    folder = EXTERNAL / "essential_tremor" / "raw"

    for file in folder.glob("*.mat"):
        print(f"\nFile: {file.name}")
        try:
            data = scipy.io.loadmat(file)
            keys = [k for k in data if not k.startswith("__")]
            print("Variables:", keys)

            for key in keys:
                value = data[key]
                print(
                    f"  {key}: type={type(value).__name__}, "
                    f"shape={getattr(value, 'shape', None)}, "
                    f"dtype={getattr(value, 'dtype', None)}"
                )
        except Exception as exc:
            print("Could not inspect with scipy:", exc)


def inspect_ms_csv():
    print("\n" + "=" * 65)
    print("MULTIPLE SCLEROSIS - CSV FILES")
    print("=" * 65)

    folder = EXTERNAL / "multiple_sclerosis" / "raw"

    for file in folder.glob("*.csv"):
        df = pd.read_csv(file)

        print(f"\nFile: {file.name}")
        print("Shape:", df.shape)
        print("Columns:", list(df.columns))
        print("Missing values:", int(df.isna().sum().sum()))

        print("\nRaw Belt values:")
        print(df["Belt"].value_counts(dropna=False).to_string())

        # Diagnostic only: do not modify the original CSV.
        normalized_belt = (
            df["Belt"].astype(str)
            .str.replace(r"^\\n", "", regex=True)
            .str.strip()
        )

        print("\nBelt values after proposed prefix cleanup:")
        print(normalized_belt.value_counts(dropna=False).to_string())

        print("\nPA_ID values:")
        print(sorted(df["PA_ID"].dropna().unique().tolist()))

        print("\nTime range (Millis):")
        print(df["Millis"].min(), "to", df["Millis"].max())

        print("\nSensor statistics:")
        print(
            df[["Ax", "Ay", "Az", "Gx", "Gy", "Gz"]]
            .describe()
            .round(3)
        )


def inspect_parkinson_parquet():
    print("\n" + "=" * 65)
    print("PARKINSON'S ALAMEDA - PARQUET FILES")
    print("=" * 65)

    folder = (
        EXTERNAL
        / "parkinsons_alameda"
        / "extracted"
        / "PD GeneActiv Dataset"
    )

    files = list(folder.rglob("*.parquet"))
    print("Total Parquet files:", len(files))

    total_rows = 0

    for file in files:
        try:
            parquet_file = pq.ParquetFile(file)
            metadata = parquet_file.metadata
            total_rows += metadata.num_rows

            print(f"\nFile: {file.relative_to(folder)}")
            print("Rows:", metadata.num_rows)
            print("Row groups:", metadata.num_row_groups)
            print("Schema:")
            print(parquet_file.schema)

            # Read only a small sample, not the complete recording.
            sample = parquet_file.read_row_group(0).slice(0, 3).to_pandas()
            print("Sample:")
            print(sample.to_string(index=False))

        except Exception as exc:
            print(f"ERROR reading {file.name}: {exc}")

    print("\nTotal rows across Parquet files:", total_rows)


def inspect_json_files():
    print("\n" + "=" * 65)
    print("PARKINSON'S ALAMEDA - JSON METADATA")
    print("=" * 65)

    folder = (
        EXTERNAL
        / "parkinsons_alameda"
        / "extracted"
        / "PD GeneActiv Dataset"
    )

    files = list(folder.rglob("*.json"))
    print("Total JSON files:", len(files))

    for file in files:
        print(f"\nFile: {file.relative_to(folder)}")

        try:
            with file.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)

            if isinstance(data, dict):
                print("Top-level keys:", list(data.keys()))
            elif isinstance(data, list):
                print("Top-level list length:", len(data))
                if data:
                    print("First item type:", type(data[0]).__name__)
            else:
                print("Data type:", type(data).__name__)

            print("Preview:", repr(data)[:1000])

        except Exception as exc:
            print("Could not read JSON:", exc)


def inspect_excel_files():
    print("\n" + "=" * 65)
    print("PARKINSON'S CLINICAL EXCEL FILES")
    print("=" * 65)

    folder = (
        EXTERNAL
        / "parkinsons_alameda"
        / "extracted"
        / "PD GeneActiv Dataset"
        / "Clinical Annotations"
    )

    for file in folder.glob("*.xlsx"):
        print(f"\nFile: {file.name}")

        try:
            workbook = pd.ExcelFile(file)
            print("Sheets:", workbook.sheet_names)

            for sheet in workbook.sheet_names:
                df = pd.read_excel(file, sheet_name=sheet, nrows=5)
                print(f"\nSheet: {sheet}")
                print("Columns:", list(df.columns))
                print(df.to_string(index=False))

        except Exception as exc:
            print("Could not inspect Excel:", exc)


if __name__ == "__main__":
    inspect_mat_files()
    inspect_ms_csv()
    inspect_parkinson_parquet()
    inspect_json_files()
    inspect_excel_files()

    print("\n" + "=" * 65)
    print("EXTERNAL DATASET INSPECTION COMPLETED")
    print("=" * 65)
