
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "external" / "parkinsons_alameda"

TARGET_FILES = [
    "ALAMEDA-CRF-PD-Pilot.xlsx",
    "ALAMEDA-pd-pilot-question-reference.xlsx",
    "ALAMEDA-pd-pilot-target-vars.xlsx",
]

print("=" * 75)
print("ALAMEDA CLINICAL WORKBOOK INSPECTION")
print("=" * 75)

for filename in TARGET_FILES:

    print("\n" + "=" * 75)
    print("SEARCHING:", filename)
    print("=" * 75)

    matches = list(DATA_DIR.rglob(filename))

    if not matches:
        print("NOT FOUND")
        continue

    for path in matches:

        print("\nACTUAL FILE PATH:", path)

        try:
            workbook = pd.ExcelFile(path)

            print("\nSHEETS:")
            for sheet in workbook.sheet_names:
                print(" -", sheet)

            for sheet in workbook.sheet_names:

                print("\n" + "-" * 65)
                print("SHEET:", sheet)
                print("-" * 65)

                df = pd.read_excel(
                    path,
                    sheet_name=sheet,
                    nrows=8
                )

                print("Columns:")
                for column in df.columns:
                    print(" -", repr(column))

                print("\nSample rows:")
                print(df.to_string(index=False, max_cols=15))

        except Exception as error:
            print("ERROR:", error)

print("\n" + "=" * 75)
print("INSPECTION COMPLETED")
print("=" * 75)
