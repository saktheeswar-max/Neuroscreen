
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CLINICAL_DIR = (
    ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
    / "Clinical Annotations"
)

KEYWORDS = [
    "diagnos", "criteria", "disease", "patient",
    "randomid", "inclusion", "exclusion", "parkinson",
    "pid", "clinical"
]


def main():
    print("=" * 75)
    print("ALAMEDA CLINICAL DIAGNOSIS AND CRITERIA INSPECTION")
    print("=" * 75)

    workbooks = sorted(CLINICAL_DIR.glob("*.xlsx"))

    if not workbooks:
        print("ERROR: No Excel workbooks found in:", CLINICAL_DIR)
        return

    for workbook in workbooks:
        print("\n" + "=" * 75)
        print("WORKBOOK:", workbook.name)
        print("=" * 75)

        try:
            excel = pd.ExcelFile(workbook)
        except Exception as exc:
            print("Could not open workbook:", exc)
            continue

        print("Sheets:", excel.sheet_names)

        for sheet in excel.sheet_names:
            try:
                df = pd.read_excel(workbook, sheet_name=sheet)
            except Exception as exc:
                print(f"\nCould not read sheet {sheet}: {exc}")
                continue

            print("\n" + "-" * 65)
            print("SHEET:", sheet)
            print("Rows:", len(df))
            print("Columns:", len(df.columns))
            print("Column names:")

            for column in df.columns:
                print("  -", column)

            relevant_columns = [
                column for column in df.columns
                if any(
                    keyword in str(column).lower()
                    for keyword in KEYWORDS
                )
            ]

            if relevant_columns:
                print("\nRelevant data preview:")
                print(
                    df[relevant_columns]
                    .head(20)
                    .to_string(index=False)
                )

            # Specifically show rows containing non-empty criteria values.
            criteria_columns = [
                column for column in df.columns
                if "criteria" in str(column).lower()
                or "diagnos" in str(column).lower()
            ]

            for column in criteria_columns:
                valid = df[df[column].notna()]

                print(f"\nNon-empty values in {column}:")
                if len(valid):
                    display_columns = list(dict.fromkeys(
                        relevant_columns + [column]
                    ))
                    print(
                        valid[display_columns]
                        .head(50)
                        .to_string(index=False)
                    )
                else:
                    print("No non-empty values.")

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
