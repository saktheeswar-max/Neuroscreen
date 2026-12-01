
from pathlib import Path
import json
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "external" / "parkinsons_alameda"
EXTRACTED = DATA_DIR / "extracted"

CLINICAL_DIR = (
    EXTRACTED
    / "PD GeneActiv Dataset"
    / "Clinical Annotations"
)

PATIENT_FILE = CLINICAL_DIR / "ALAMEDA-CRF-PD-Pilot.xlsx"
VISIT_FILE = CLINICAL_DIR / "ALAMEDA-CRF-PD-Pilot.xlsx"

OUTPUT_DIR = ROOT / "ai" / "multiclass"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_id(value):
    """Normalize an identifier for case-insensitive comparison."""

    if pd.isna(value):
        return None

    return str(value).strip().casefold()


def print_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


# ============================================================
# 3. MAIN PROGRAM
# ============================================================

def main():

    print_section("ALAMEDA PATIENT AND RECORDING MATCHING")

    # --------------------------------------------------------
    # STEP 1: CHECK CLINICAL WORKBOOK
    # --------------------------------------------------------

    if not PATIENT_FILE.exists():
        raise FileNotFoundError(
            f"Clinical workbook not found: {PATIENT_FILE}"
        )

    # --------------------------------------------------------
    # STEP 2: LOAD CLINICAL PATIENTS
    # --------------------------------------------------------

    patients = pd.read_excel(
        PATIENT_FILE,
        sheet_name="Patients"
    )

    visits = pd.read_excel(
        VISIT_FILE,
        sheet_name="Visits"
    )

    required_patient_columns = [
        "PatientID",
        "RandomID",
        "Age",
        "Sex",
        "Age_onset"
    ]

    missing_columns = [
        column
        for column in required_patient_columns
        if column not in patients.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing clinical patient columns: {missing_columns}"
        )

    patients["normalized_id"] = (
        patients["RandomID"].apply(normalize_id)
    )

    print_section("CLINICAL PATIENT SUMMARY")

    print("Patient records:", len(patients))

    print(
        "Unique PatientIDs:",
        patients["PatientID"].nunique()
    )

    print(
        "Unique RandomIDs:",
        patients["normalized_id"].nunique()
    )

    print("\nCLINICAL PATIENT IDENTIFIERS:")

    print(
        patients[
            ["PatientID", "RandomID"]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # STEP 3: LOAD ALL METADATA JSON FILES
    # --------------------------------------------------------

    metadata_records = []

    json_files = list(EXTRACTED.rglob("*.json"))

    print_section("METADATA DISCOVERY")

    print("JSON files discovered:", len(json_files))

    for path in json_files:

        try:

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            if not isinstance(data, dict):
                continue

            if "patient_id" not in data:
                continue

            patient_id = str(
                data["patient_id"]
            ).strip()

            metadata_records.append({

                "patient_id": patient_id,

                "normalized_id": normalize_id(
                    patient_id
                ),

                "metadata_file": str(path),

                "filename": data.get("Filename"),

                "sample_rate": data.get("SampleRate"),

                "read_ok": data.get("ReadOK"),

                "calib_ok": data.get("CalibOK"),

                "start_time": data.get("StartTime"),

                "end_time": data.get("EndTime"),

                "wear_time_days": data.get("WearTime(days)")

            })

        except Exception as error:

            print("\nMetadata reading error:")
            print("File:", path)
            print("Error:", error)

    if not metadata_records:

        raise RuntimeError(
            "No metadata JSON records containing patient_id were found."
        )

    metadata = pd.DataFrame(metadata_records)

    print_section("METADATA SUMMARY")

    print("Metadata records:", len(metadata))

    print(
        "Unique exact patient IDs:",
        metadata["patient_id"].nunique()
    )

    print(
        "Unique case-insensitive patient IDs:",
        metadata["normalized_id"].nunique()
    )

    print("\nSAMPLE RATE DISTRIBUTION:")

    print(
        metadata["sample_rate"].value_counts(
            dropna=False
        ).to_string()
    )

    print("\nREAD STATUS:")

    print(
        metadata["read_ok"].value_counts(
            dropna=False
        ).to_string()
    )

    print("\nCALIBRATION STATUS:")

    print(
        metadata["calib_ok"].value_counts(
            dropna=False
        ).to_string()
    )

    # --------------------------------------------------------
    # STEP 4: MATCH METADATA TO CLINICAL PATIENTS
    # --------------------------------------------------------

    clinical_ids = set(
        patients["normalized_id"].dropna()
    )

    metadata["clinical_match"] = (
        metadata["normalized_id"].isin(clinical_ids)
    )

    matched_count = int(
        metadata["clinical_match"].sum()
    )

    unmatched_count = (
        len(metadata) - matched_count
    )

    print_section("PATIENT MATCHING SUMMARY")

    print("Total metadata records:", len(metadata))

    print("Matched metadata records:", matched_count)

    print("Unmatched metadata records:", unmatched_count)

    print("\nUNMATCHED METADATA IDENTIFIERS:")

    unmatched = metadata.loc[
        ~metadata["clinical_match"],
        ["patient_id", "metadata_file"]
    ]

    if unmatched.empty:

        print("None")

    else:

        print(
            unmatched.to_string(index=False)
        )

    # --------------------------------------------------------
    # STEP 5: CHECK CASE-SENSITIVE IDENTIFIER VARIATIONS
    # --------------------------------------------------------

    print_section("CASE VARIATIONS IN METADATA")

    for normalized_id, group in metadata.groupby(
        "normalized_id",
        dropna=True
    ):

        original_ids = sorted(
            group["patient_id"].unique()
        )

        if len(original_ids) > 1:

            print(original_ids)

    print_section("CASE VARIATIONS IN CLINICAL PATIENTS")

    for normalized_id, group in patients.groupby(
        "normalized_id",
        dropna=True
    ):

        original_ids = sorted(
            group["RandomID"].astype(str).unique()
        )

        if len(original_ids) > 1:

            print(original_ids)

    # --------------------------------------------------------
    # STEP 6: PARTICIPANT COVERAGE
    # --------------------------------------------------------

    metadata_patient_ids = set(
        metadata["normalized_id"].dropna()
    )

    clinical_patient_ids = set(
        patients["normalized_id"].dropna()
    )

    clinical_without_recordings = (
        clinical_patient_ids - metadata_patient_ids
    )

    recorded_patient_ids = (
        clinical_patient_ids & metadata_patient_ids
    )

    print_section("PARTICIPANT COVERAGE")

    print(
        "Clinical participants:",
        len(clinical_patient_ids)
    )

    print(
        "Participants with recordings:",
        len(recorded_patient_ids)
    )

    print(
        "Participants without recordings:",
        len(clinical_without_recordings)
    )

    if clinical_without_recordings:

        print("\nCLINICAL PATIENTS WITHOUT RECORDINGS:")

        missing_patients = patients[
            patients["normalized_id"].isin(
                clinical_without_recordings
            )
        ]

        print(
            missing_patients[
                ["PatientID", "RandomID"]
            ].to_string(index=False)
        )

    else:

        print("\nEvery clinical participant has a metadata match.")

    # --------------------------------------------------------
    # STEP 7: CREATE PATIENT LOOKUP
    # --------------------------------------------------------

    patient_lookup = patients[
        [
            "normalized_id",
            "PatientID",
            "RandomID",
            "Age",
            "Sex",
            "Age_onset"
        ]
    ].drop_duplicates(
        subset=["normalized_id"]
    )

    # --------------------------------------------------------
    # STEP 8: MERGE METADATA WITH CLINICAL INFORMATION
    # --------------------------------------------------------

    matched = metadata.merge(
        patient_lookup,
        on="normalized_id",
        how="left",
        suffixes=("_metadata", "_clinical"),
        validate="many_to_one"
    )

    # --------------------------------------------------------
    # STEP 9: RECORDING COUNTS PER PARTICIPANT
    # --------------------------------------------------------

    print_section("RECORDING COUNTS PER PARTICIPANT")

    recording_counts = (
        metadata.groupby("normalized_id")
        .agg(
            recording_files=("filename", "count"),
            patient_id=("patient_id", "first"),
            sample_rate=("sample_rate", "first"),
            read_ok=("read_ok", "all"),
            calib_ok=("calib_ok", "all")
        )
        .reset_index()
    )

    print(
        recording_counts.to_string(index=False)
    )

    # --------------------------------------------------------
    # STEP 10: IDENTIFY CALIBRATION FAILURES
    # --------------------------------------------------------

    print_section("CALIBRATION FAILURE REPORT")

    calibration_failures = metadata[
        metadata["calib_ok"].astype(str).str.strip().isin(
            ["0", "0.0", "False"]
        )
    ]

    if calibration_failures.empty:

        print("No calibration failures found.")

    else:

        print(
            calibration_failures[
                [
                    "patient_id",
                    "filename",
                    "metadata_file",
                    "calib_ok"
                ]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # STEP 11: SAVE OUTPUT FILES
    # --------------------------------------------------------

    metadata.to_csv(
        OUTPUT_DIR / "alameda_metadata_matching.csv",
        index=False
    )

    matched.to_csv(
        OUTPUT_DIR / "alameda_patient_mapping.csv",
        index=False
    )

    patients.to_csv(
        OUTPUT_DIR / "alameda_clinical_patients.csv",
        index=False
    )

    visits.to_csv(
        OUTPUT_DIR / "alameda_clinical_visits.csv",
        index=False
    )

    recording_counts.to_csv(
        OUTPUT_DIR / "alameda_recording_counts.csv",
        index=False
    )

    calibration_failures.to_csv(
        OUTPUT_DIR / "alameda_calibration_failures.csv",
        index=False
    )

    # --------------------------------------------------------
    # STEP 12: FINAL SUMMARY
    # --------------------------------------------------------

    print_section("OUTPUT FILES CREATED")

    output_files = [
        "alameda_metadata_matching.csv",
        "alameda_patient_mapping.csv",
        "alameda_clinical_patients.csv",
        "alameda_clinical_visits.csv",
        "alameda_recording_counts.csv",
        "alameda_calibration_failures.csv"
    ]

    for filename in output_files:

        print(" -", OUTPUT_DIR / filename)

    print_section("FINAL SUMMARY")

    print("Clinical patients:", len(clinical_patient_ids))

    print("Metadata records:", len(metadata))

    print("Matched metadata records:", matched_count)

    print("Unmatched metadata records:", unmatched_count)

    print(
        "Participants represented in metadata:",
        len(recorded_patient_ids)
    )

    print(
        "Participants without recordings:",
        len(clinical_without_recordings)
    )

    print(
        "Calibration failure records:",
        len(calibration_failures)
    )

    print("\nPATIENT MATCHING COMPLETED SUCCESSFULLY")


# ============================================================
# 13. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
