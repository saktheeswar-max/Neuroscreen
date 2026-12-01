
from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "ai" / "multiclass"
    / "alameda_nearest_visit_matches.csv"
)

OUTPUT_DIR = ROOT / "ai" / "multiclass"

df = pd.read_csv(INPUT_FILE)

df["days_difference"] = pd.to_numeric(
    df["days_difference"],
    errors="coerce"
)

df["recording_start"] = pd.to_datetime(
    df["recording_start"],
    errors="coerce",
    utc=True
)

df["visit_date"] = pd.to_datetime(
    df["visit_date"],
    errors="coerce",
    utc=True
)


# --------------------------------------------------
# 1. DATE DIFFERENCE CATEGORIES
# --------------------------------------------------

def classify_difference(days):

    if pd.isna(days):
        return "DATE_UNAVAILABLE"

    if days <= 1:
        return "WITHIN_1_DAY"

    if days <= 7:
        return "1_TO_7_DAYS"

    if days <= 30:
        return "7_TO_30_DAYS"

    return "OVER_30_DAYS"


df["date_category"] = (
    df["days_difference"].apply(classify_difference)
)

print("=" * 75)
print("ALAMEDA DATE MISMATCH AUDIT")
print("=" * 75)

print("\nDATE CATEGORY SUMMARY")

print(
    df["date_category"]
    .value_counts(dropna=False)
    .to_string()
)


# --------------------------------------------------
# 2. EXTRACT DATE FROM RECORDING FILENAME
# --------------------------------------------------

def extract_filename_date(filename):

    if not isinstance(filename, str):
        return pd.NaT

    matches = re.findall(
        r"20\d{2}-\d{2}-\d{2}",
        filename
    )

    if not matches:
        return pd.NaT

    return pd.to_datetime(
        matches[0],
        errors="coerce",
        utc=True
    )


df["filename_date"] = (
    df["filename"].apply(extract_filename_date)
)

df["metadata_filename_date_difference"] = (
    (
        df["recording_start"].dt.normalize()
        - df["filename_date"].dt.normalize()
    ).dt.total_seconds().abs() / 86400
)


# --------------------------------------------------
# 3. SHOW LARGE CLINICAL DATE DIFFERENCES
# --------------------------------------------------

suspicious = df[
    df["days_difference"] > 30
].copy()

print("\n" + "=" * 75)
print("RECORDINGS MORE THAN 30 DAYS FROM NEAREST VISIT")
print("=" * 75)

columns = [
    "patient_id",
    "filename",
    "recording_start",
    "filename_date",
    "visit_date",
    "days_difference",
    "metadata_filename_date_difference",
    "calib_ok"
]

print(
    suspicious[columns].to_string(index=False)
)


# --------------------------------------------------
# 4. CHECK ALL FILENAME / METADATA DATE DIFFERENCES
# --------------------------------------------------

print("\n" + "=" * 75)
print("FILENAME DATE VS METADATA START DATE")
print("=" * 75)

print(
    df[
        [
            "patient_id",
            "filename",
            "recording_start",
            "filename_date",
            "metadata_filename_date_difference"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# 5. SAVE AUDIT REPORTS
# --------------------------------------------------

df.to_csv(
    OUTPUT_DIR / "alameda_date_audit_all.csv",
    index=False
)

suspicious.to_csv(
    OUTPUT_DIR / "alameda_date_audit_suspicious.csv",
    index=False
)

print("\nREPORTS SAVED:")
print("alameda_date_audit_all.csv")
print("alameda_date_audit_suspicious.csv")

print("\nDATE AUDIT COMPLETED")
