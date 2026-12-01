
from pathlib import Path
import json
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

EXTRACTED = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted"
)

CLINICAL_DIR = (
    EXTRACTED / "PD GeneActiv Dataset"
    / "Clinical Annotations"
)

WORKBOOK = CLINICAL_DIR / "ALAMEDA-CRF-PD-Pilot.xlsx"

OUTPUT_DIR = ROOT / "ai" / "multiclass"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_id(value):
    if pd.isna(value):
        return None
    return str(value).strip().casefold()


def parse_date(value):
    if value is None or pd.isna(value):
        return pd.NaT

    return pd.to_datetime(
        value,
        errors="coerce",
        utc=True
    )


# ============================================================
# LOAD CLINICAL VISITS
# ============================================================

print("=" * 75)
print("ALAMEDA RECORDING-TO-CLINICAL-VISIT MATCHING")
print("=" * 75)

visits = pd.read_excel(
    WORKBOOK,
    sheet_name="Visits"
)

visits["normalized_id"] = (
    visits["PID"].map(
        pd.read_excel(
            WORKBOOK,
            sheet_name="Patients"
        ).set_index("PatientID")["RandomID"].to_dict()
    ).map(normalize_id)
)

visits["VisitDate_parsed"] = pd.to_datetime(
    visits["VisitDate"],
    errors="coerce",
    utc=True
)

print("\nCLINICAL VISITS")
print("Total visits:", len(visits))
print(
    "Unique participants:",
    visits["normalized_id"].nunique()
)

# ============================================================
# LOAD RECORDING METADATA
# ============================================================

recordings = []

for path in EXTRACTED.rglob("*.json"):

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            continue

        if "patient_id" not in data:
            continue

        recordings.append({
            "patient_id": str(data["patient_id"]).strip(),
            "normalized_id": normalize_id(data["patient_id"]),
            "filename": data.get("Filename"),
            "start_time": data.get("StartTime"),
            "end_time": data.get("EndTime"),
            "calib_ok": data.get("CalibOK"),
            "read_ok": data.get("ReadOK"),
            "metadata_file": str(path)
        })

    except Exception as error:
        print("Metadata error:", path, error)

recordings = pd.DataFrame(recordings)

recordings["recording_start"] = (
    recordings["start_time"].map(parse_date)
)

recordings["recording_end"] = (
    recordings["end_time"].map(parse_date)
)

print("\nRECORDINGS")
print("Metadata records:", len(recordings))
print(
    "Unique participants:",
    recordings["normalized_id"].nunique()
)

# ============================================================
# MATCH EACH RECORDING TO ALL VISITS OF THAT PARTICIPANT
# ============================================================

results = []

for _, recording in recordings.iterrows():

    patient_visits = visits[
        visits["normalized_id"] == recording["normalized_id"]
    ]

    if patient_visits.empty:

        results.append({
            "patient_id": recording["patient_id"],
            "filename": recording["filename"],
            "recording_start": recording["recording_start"],
            "recording_end": recording["recording_end"],
            "calib_ok": recording["calib_ok"],
            "read_ok": recording["read_ok"],
            "visit_id": None,
            "visit_date": None,
            "days_difference": None,
            "match_status": "NO_CLINICAL_VISIT"
        })

        continue

    for _, visit in patient_visits.iterrows():

        recording_date = recording["recording_start"]
        visit_date = visit["VisitDate_parsed"]

        if pd.isna(recording_date) or pd.isna(visit_date):
            difference = None
            status = "DATE_UNAVAILABLE"
        else:
            difference = abs(
                (recording_date - visit_date).total_seconds()
            ) / 86400

            status = "DATE_COMPARISON_AVAILABLE"

        results.append({

            "patient_id": recording["patient_id"],

            "filename": recording["filename"],

            "recording_start": recording["recording_start"],

            "recording_end": recording["recording_end"],

            "calib_ok": recording["calib_ok"],

            "read_ok": recording["read_ok"],

            "visit_id": visit["VisitID"],

            "visit_date": visit["VisitDate"],

            "phase": visit.get("Phase"),

            "hoehn_yahr": visit.get("HoehnYahr"),

            "schwab_england": visit.get("SchwabEngland"),

            "days_difference": difference,

            "match_status": status
        })


matches = pd.DataFrame(results)

# ============================================================
# FIND NEAREST VISIT FOR EACH RECORDING
# ============================================================

valid_matches = matches[
    matches["days_difference"].notna()
].copy()

nearest_indices = (
    valid_matches.groupby(
        ["patient_id", "filename"]
    )["days_difference"].idxmin()
)

nearest = valid_matches.loc[
    nearest_indices
].sort_values(
    ["patient_id", "filename"]
)

# ============================================================
# SAVE REPORTS
# ============================================================

matches.to_csv(
    OUTPUT_DIR / "alameda_all_visit_comparisons.csv",
    index=False
)

nearest.to_csv(
    OUTPUT_DIR / "alameda_nearest_visit_matches.csv",
    index=False
)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)
print("NEAREST CLINICAL VISIT FOR EACH RECORDING")
print("=" * 75)

if nearest.empty:
    print("No valid date comparisons were possible.")
else:
    print(
        nearest[
            [
                "patient_id",
                "filename",
                "recording_start",
                "visit_id",
                "visit_date",
                "days_difference",
                "hoehn_yahr",
                "calib_ok"
            ]
        ].to_string(index=False)
    )

print("\n" + "=" * 75)
print("DATE MATCHING SUMMARY")
print("=" * 75)

print("Total recordings:", len(recordings))
print("Total recording-visit comparisons:", len(matches))
print("Recordings with a date match:", len(nearest))

if not nearest.empty:

    print("\nNEAREST VISIT DISTANCE DISTRIBUTION:")

    print(
        nearest["days_difference"]
        .describe()
        .to_string()
    )

print("\nOUTPUT FILES:")
print(" - alameda_all_visit_comparisons.csv")
print(" - alameda_nearest_visit_matches.csv")

print("\nDATE MATCHING COMPLETED")
