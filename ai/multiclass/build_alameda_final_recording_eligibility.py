
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "docs" / "dataset_audit" / "alameda"

INPUT = AUDIT_DIR / "alameda_recording_clinical_temporal_audit_v2.csv"
OUTPUT = AUDIT_DIR / "alameda_final_recording_eligibility.csv"
SUMMARY = AUDIT_DIR / "alameda_final_eligibility_summary.csv"

if not INPUT.exists():
    raise FileNotFoundError(f"Missing temporal audit: {INPUT}")

df = pd.read_csv(INPUT)

required = [
    "recording_folder_id",
    "patient_id",
    "Criteria",
    "manifest_status",
    "clinical_linkage_status",
    "temporal_review_status",
    "hours_from_assessment_to_recording_period",
    "linkage_matched",
    "motor_matched",
    "quality_matched",
    "recording_start",
    "recording_end",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

if len(df) != 22 or df["recording_folder_id"].nunique() != 22:
    raise ValueError("Expected 22 unique recording sessions.")

for col in ["linkage_matched", "motor_matched", "quality_matched"]:
    values = df[col].astype(str).str.lower()
    if not values.eq("true").all():
        raise ValueError(f"Unmatched records found in {col}")

allowed_quality = {
    "REVIEW_ACCEPTANCE",
    "QUARANTINE_DUPLICATE",
    "QUARANTINE_CALIBRATION",
    "QUARANTINE_SIGNAL_QUALITY",
}

if not df["manifest_status"].isin(allowed_quality).all():
    raise ValueError("Unknown quality status. Manual inspection needed.")

def review_record(row):
    quality = row["manifest_status"]
    criterion = row["Criteria"]
    temporal = row["temporal_review_status"]

    flags = []

    if quality.startswith("QUARANTINE_"):
        flags.append(quality)

    if criterion == "Possible":
        flags.append("POSSIBLE_CRITERION_UNRESOLVED")
    elif criterion != "Probable":
        flags.append("UNKNOWN_CLINICAL_CRITERION")

    if temporal != "ASSESSMENT_WITHIN_EXACT_RECORDING_PERIOD":
        flags.append("ASSESSMENT_OUTSIDE_RECORDING")

    hours = pd.to_numeric(
        row["hours_from_assessment_to_recording_period"],
        errors="coerce",
    )

    if pd.isna(hours):
        flags.append("TEMPORAL_DISTANCE_UNKNOWN")
    elif hours > 24 * 7:
        flags.append("ASSESSMENT_MORE_THAN_7_DAYS_AWAY")

    if quality.startswith("QUARANTINE_"):
        category = "QUARANTINED"
    elif criterion == "Possible":
        category = "HOLD_CLINICAL_CRITERION"
    elif criterion != "Probable":
        category = "HOLD_UNKNOWN_CRITERION"
    elif pd.isna(hours) or hours > 24 * 7:
        category = "HOLD_TEMPORAL_REVIEW"
    elif temporal != "ASSESSMENT_WITHIN_EXACT_RECORDING_PERIOD":
        category = "REVIEW_NONCONTEMPORANEOUS_ASSESSMENT"
    else:
        category = "REVIEW_PROBABLE_COHORT"

    return pd.Series({
        "eligibility_review_category": category,
        "eligibility_review_flags": ";".join(flags),
        "training_approved_final": False,
        "external_validation_approved": False,
        "requires_manual_review": True,
    })

result = df.apply(review_record, axis=1)

review = pd.concat([
    df[[
        "recording_folder_id",
        "patient_id",
        "PatientID",
        "Criteria",
        "recording_start",
        "recording_end",
        "clinical_assessment_datetime",
        "clinical_UPDRS_3_total",
        "manifest_status",
        "clinical_linkage_status",
        "temporal_review_status",
        "hours_from_assessment_to_recording_period",
        "missing_percentage",
        "calibration_status",
        "motor_assessment_available",
    ]].copy(),
    result,
], axis=1)

# One participant can have several sessions.
# Do not mistake recording counts for participant counts.
review["participant_session_count"] = (
    review.groupby("PatientID")["recording_folder_id"]
    .transform("count")
)

summary = (
    review.groupby(
        ["Criteria", "eligibility_review_category"],
        dropna=False,
    )
    .agg(
        recording_sessions=("recording_folder_id", "count"),
        unique_participants=("PatientID", "nunique"),
    )
    .reset_index()
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
review.to_csv(OUTPUT, index=False)
summary.to_csv(SUMMARY, index=False)

print("\n========== ALAMEDA ELIGIBILITY REVIEW ==========")
print("Recording sessions:", len(review))
print("Unique participants:", review["PatientID"].nunique())

print("\nEligibility categories:")
print(review["eligibility_review_category"].value_counts())

print("\nClinical criteria (sessions):")
print(review["Criteria"].value_counts())

print("\nClinical criteria (unique participants):")
print(review.groupby("Criteria")["PatientID"].nunique())

print("\nTraining approved:",
      int(review["training_approved_final"].sum()))

print("\nSaved:")
print(OUTPUT)
print(SUMMARY)

print("\nAll records remain subject to manual review.")
