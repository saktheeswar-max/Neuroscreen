
from pathlib import Path
from openpyxl import load_workbook

root = Path(
    "data/external/parkinsons_alameda/extracted/PD GeneActiv Dataset"
)

files = sorted(root.rglob("*.xlsx"))

print("Excel workbooks found:", len(files))

for path in files:
    print("\n" + "=" * 70)
    print("WORKBOOK:", path)
    
    wb = load_workbook(path, read_only=True, data_only=True)

    for ws in wb.worksheets:
        print(f"\nSHEET: {ws.title}")
        print("DIMENSIONS:", ws.max_row, "rows x", ws.max_column, "columns")

        for row in ws.iter_rows(
            min_row=1,
            max_row=min(ws.max_row, 8),
            values_only=True
        ):
            print(row)

    wb.close()
