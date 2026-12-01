
from pathlib import Path, PureWindowsPath
import re
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_FILE = (
    PROJECT_ROOT / "ai" / "multiclass"
    / "alameda_patient_mapping.csv"
)

AUDIT_DIR = PROJECT_ROOT / "docs" / "dataset_audit" / "alameda"

LINKAGE_FILE = AUDIT_DIR / "alameda_clinical_linkage_manifest.csv"
MOTOR_FILE = AUDIT_DIR / "alameda_motor_assessment_review.csv"
QUALITY_FILE = AUDIT_DIR / "alameda_master_quality_manifest.csv"

OUTPUT_FILE = (
    AUDIT_DIR / "alameda_recording_clinical_temporal_audit_v2.csv"
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_id(value):
    """Normalize recording IDs for reliable matching."""

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    value = re.sub(
        r"\.(json|csv|parquet|bin)$",
        "",
        value,
    )

    return re.sub(r"[^a-z0-9]", "", value)


def get_recording_folder(metadata_path):
    """Extract canonical recording folder from metadata path."""

    if pd.isna(metadata_path):
        return ""

    path = str(metadata_path).strip().replace("/", "\\")

    return PureWindowsPath(path).parent.name


def find_id_column(df, source_name):

    candidates = [
        "recording_id",
        "recording_folder_id",
        "canonical_recording_id",
        "recording_folder",
        "recording",
    ]

    for column in candidates:

        if column in df.columns:
            return column

    raise ValueError(
        f"Recording ID column not found in {source_name}.\n"
        f"Available columns: {list(df.columns)}"
    )


def load_report(path, source_name):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {source_name}:\n{path}"
        )

    df = pd.read_csv(path)

    id_column = find_id_column(df, source_name)

    df = df.copy()

    df["_join_key"] = df[id_column].apply(normalize_id)

    if df["_join_key"].eq("").any():
        raise ValueError(
            f"Blank recording IDs found in {source_name}."
        )

    if df["_join_key"].duplicated().any():

        duplicates = df.loc[
            df["_join_key"].duplicated(keep=False),
            id_column
        ].tolist()

        raise ValueError(
            f"Duplicate recording IDs in {source_name}: "
            f"{duplicates}"
        )

    return df


def merge_report(base, report, source_name):

    before_count = len(base)

    # Avoid creating unnecessary duplicate columns.
    keep_columns = ["_join_key"] + [
        col
        for col in report.columns
        if col != "_join_key" and col not in base.columns
    ]

    report = report[keep_columns]

    merged = base.merge(
        report,
        on="_join_key",
        how="left",
        validate="one_to_one",
        indicator=f"_{source_name}_merge",
    )

    if len(merged) != before_count:

        raise RuntimeError(
            f"{source_name} merge changed row count."
        )

    merged[f"{source_name}_matched"] = (
        merged[f"_{source_name}_merge"] == "both"
    )

    merged.drop(
        columns=[f"_{source_name}_merge"],
        inplace=True,
    )

    return merged


# ============================================================
# 3. LOAD RECORDING MAPPING
# ============================================================

print("\nLoading ALAMEDA recording mapping...")

if not MAPPING_FILE.exists():

    raise FileNotFoundError(
        f"Mapping file not found:\n{MAPPING_FILE}"
    )

mapping = pd.read_csv(MAPPING_FILE)

required_columns = [
    "patient_id",
    "metadata_file",
    "start_time",
    "end_time",
]

missing_columns = [
    col for col in required_columns
    if col not in mapping.columns
]

if missing_columns:

    raise ValueError(
        f"Mapping file is missing columns: {missing_columns}"
    )

mapping = mapping.copy()

# Canonical recording ID from metadata folder.
mapping["recording_folder_id"] = (
    mapping["metadata_file"].apply(get_recording_folder)
)

mapping["_join_key"] = (
    mapping["recording_folder_id"].apply(normalize_id)
)

if mapping["_join_key"].eq("").any():
    raise ValueError("Some recording folder IDs are blank.")

if mapping["_join_key"].duplicated().any():
    raise ValueError("Duplicate recording folders in mapping.")

# Actual recording timestamps.
mapping["recording_start"] = pd.to_datetime(
    mapping["start_time"],
    errors="coerce",
)

mapping["recording_end"] = pd.to_datetime(
    mapping["end_time"],
    errors="coerce",
)

if mapping["recording_start"].isna().any():
    raise ValueError("Invalid recording start timestamps found.")

if mapping["recording_end"].isna().any():
    raise ValueError("Invalid recording end timestamps found.")

if (
    mapping["recording_end"] < mapping["recording_start"]
).any():

    raise ValueError(
        "At least one recording ends before it starts."
    )

audit = mapping.copy()


# ============================================================
# 4. MERGE CLINICAL LINKAGE
# ============================================================

print("Loading clinical linkage manifest...")

linkage = load_report(
    LINKAGE_FILE,
    "clinical linkage",
)

audit = merge_report(
    audit,
    linkage,
    "linkage",
)


# ============================================================
# 5. MERGE MOTOR ASSESSMENT REVIEW
# ============================================================

print("Loading motor assessment review...")

motor = load_report(
    MOTOR_FILE,
    "motor assessment",
)

audit = merge_report(
    audit,
    motor,
    "motor",
)


# ============================================================
# 6. MERGE QUALITY MANIFEST
# ============================================================

print("Loading quality manifest...")

quality = load_report(
    QUALITY_FILE,
    "quality manifest",
)

audit = merge_report(
    audit,
    quality,
    "quality",
)


# ============================================================
# 7. EXACT CLINICAL TIMESTAMP COMPARISON
# ============================================================

print("Checking clinical assessment timestamps...")

# Prefer the clinical assessment date from the motor review.
# The timestamp is important: do not reduce it to calendar date.

clinical_column = None

for candidate in [
    "clinical_VisitDate",
    "VisitDate",
    "visit_date",
]:

    if candidate in audit.columns:
        clinical_column = candidate
        break

if clinical_column is None:

    raise ValueError(
        "Clinical assessment timestamp column not found."
    )

audit["clinical_assessment_datetime"] = pd.to_datetime(
    audit[clinical_column],
    errors="coerce",
)

# Calculate exact timestamp position relative to recording.
assessment = audit["clinical_assessment_datetime"]

start = audit["recording_start"]
end = audit["recording_end"]

valid = assessment.notna()

before = valid & (assessment < start)
after = valid & (assessment > end)
within = valid & ~before & ~after

audit["assessment_within_recording_period"] = within

# Hours between assessment and nearest recording boundary.
audit["hours_from_assessment_to_recording_period"] = float("nan")

audit.loc[
    before,
    "hours_from_assessment_to_recording_period"
] = (
    start[before] - assessment[before]
).dt.total_seconds() / 3600

audit.loc[
    after,
    "hours_from_assessment_to_recording_period"
] = (
    assessment[after] - end[after]
).dt.total_seconds() / 3600

audit.loc[
    within,
    "hours_from_assessment_to_recording_period"
] = 0.0

# Clear temporal categories.
audit["temporal_review_status"] = (
    "NO_CLINICAL_ASSESSMENT_TIMESTAMP"
)

audit.loc[
    within,
    "temporal_review_status"
] = "ASSESSMENT_WITHIN_EXACT_RECORDING_PERIOD"

audit.loc[
    before,
    "temporal_review_status"
] = "ASSESSMENT_BEFORE_RECORDING"

audit.loc[
    after,
    "temporal_review_status"
] = "ASSESSMENT_AFTER_RECORDING"


# ============================================================
# 8. VALIDATE ALL REPORT MATCHES
# ============================================================

print("\n========== TEMPORAL AUDIT VALIDATION ==========")

print(f"Mapping rows: {len(mapping)}")
print(f"Final rows:   {len(audit)}")

print(
    "Unique recording folders:",
    audit["_join_key"].nunique()
)

print("\nReport matches:")

for source in [
    "linkage",
    "motor",
    "quality",
]:

    count = int(audit[f"{source}_matched"].sum())

    print(f"{source}: {count}/{len(audit)}")


# ============================================================
# 9. TEMPORAL SUMMARY
# ============================================================

print("\nExact temporal review status:")

print(
    audit["temporal_review_status"].value_counts(
        dropna=False
    )
)

print("\nQuality status:")

if "manifest_status" in audit.columns:

    print(
        audit["manifest_status"].value_counts(
            dropna=False
        )
    )

elif "quality_status" in audit.columns:

    print(
        audit["quality_status"].value_counts(
            dropna=False
        )
    )

print("\nClinical criterion:")

if "Criteria" in audit.columns:

    print(
        audit["Criteria"].value_counts(
            dropna=False
        )
    )


# ============================================================
# 10. STOP IF ANY REPORT MATCH IS MISSING
# ============================================================

if len(audit) != 22:

    raise RuntimeError(
        f"Expected 22 sessions, found {len(audit)}."
    )

if audit["_join_key"].nunique() != 22:

    raise RuntimeError(
        "Expected 22 unique recording IDs."
    )

match_columns = [
    "linkage_matched",
    "motor_matched",
    "quality_matched",
]

if not audit[match_columns].all().all():

    print("\nUnmatched recording sessions:")

    print(
        audit.loc[
            ~audit[match_columns].all(axis=1),
            [
                "recording_folder_id",
                *match_columns,
            ],
        ].to_string(index=False)
    )

    raise RuntimeError(
        "Some report joins failed. Output not saved."
    )


# ============================================================
# 11. SAVE FINAL V2 AUDIT
# ============================================================

audit.drop(
    columns=["_join_key"],
    inplace=True,
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

audit.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("\n========================================")
print("TEMPORAL AUDIT V2 COMPLETED SUCCESSFULLY")
print("========================================")

print(f"\nOutput file:\n{OUTPUT_FILE}")

print("\nFinal row count:", len(audit))

print(
    "Exact assessments within recording:",
    int(audit["assessment_within_recording_period"].sum()),
)

print("\nDo not treat this temporal check as proof")
print("that the clinical assessment represents the")
print("participant's movement during the entire recording.")
