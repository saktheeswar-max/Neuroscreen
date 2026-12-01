
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "docs" / "dataset_audit" / "alameda"
AI = ROOT / "ai" / "multiclass"

FILES = {
    "criteria": AI / "alameda_clinical_criteria.csv",
    "patients": AI / "alameda_patient_mapping.csv",
    "visits": AI / "alameda_nearest_visit_matches.csv",
    "quality": AUDIT / "alameda_master_quality_manifest.csv",
}

OUTPUT = AUDIT / "alameda_clinical_linkage_manifest.csv"


def normalize(value):
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()


def recording_folder(metadata_path):
    return Path(str(metadata_path)).parent.name


def main():
    print("=" * 75)
    print("ALAMEDA CLINICAL LINKAGE MANIFEST")
    print("=" * 75)

    for name, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} file: {path}"
            )

    criteria = pd.read_csv(FILES["criteria"])
    patients = pd.read_csv(FILES["patients"])
    visits = pd.read_csv(FILES["visits"])
    quality = pd.read_csv(FILES["quality"])

    # Normalize participant identifiers.
    criteria["normalized_id"] = criteria["RandomID"].apply(normalize)
    patients["normalized_id"] = patients["patient_id"].apply(normalize)
    visits["normalized_id"] = visits["patient_id"].apply(normalize)

    # Validate that criteria has one row per participant.
    if criteria["normalized_id"].duplicated().any():
        raise ValueError(
            "Duplicate participant IDs in clinical criteria."
        )

    # Preserve each recording as a separate row.
    result = patients.merge(
        criteria[
            ["normalized_id", "PatientID", "Criteria"]
        ],
        on="normalized_id",
        how="left",
        validate="many_to_one"
    )

    result["recording_id"] = result["metadata_file"].apply(
        recording_folder
    )

    # Each recording folder must have one quality-manifest row.
    if quality["recording_id"].duplicated().any():
        raise ValueError(
            "Duplicate recording IDs in quality manifest."
        )

    quality_columns = [
        "recording_id",
        "manifest_status",
        "calibration_status",
        "missing_percentage",
        "training_approved"
    ]

    result = result.merge(
        quality[quality_columns],
        on="recording_id",
        how="left",
        validate="one_to_one"
    )

    # A nearest-visit record is expected for each recording.
    # Match on normalized participant ID AND recording start time.
    result["recording_start_normalized"] = pd.to_datetime(
        result["start_time"], errors="coerce", utc=True
    ).dt.floor("s")

    visits["recording_start_normalized"] = pd.to_datetime(
        visits["recording_start"], errors="coerce", utc=True
    ).dt.floor("s")

    visits = visits.rename(columns={
        "visit_id": "nearest_visit_id",
        "visit_date": "nearest_visit_date",
        "phase": "nearest_visit_phase",
        "hoehn_yahr": "nearest_visit_hoehn_yahr",
        "schwab_england": "nearest_visit_schwab_england",
        "days_difference": "nearest_visit_days_difference",
        "match_status": "nearest_visit_match_status"
    })

    visit_columns = [
        "normalized_id",
        "recording_start_normalized",
        "nearest_visit_id",
        "nearest_visit_date",
        "nearest_visit_phase",
        "nearest_visit_hoehn_yahr",
        "nearest_visit_schwab_england",
        "nearest_visit_days_difference",
        "nearest_visit_match_status"
    ]

    visit_subset = visits[visit_columns].copy()

    # Verify the visit key is unique before merging.
    duplicate_visit_keys = visit_subset.duplicated(
        ["normalized_id", "recording_start_normalized"],
        keep=False
    )

    if duplicate_visit_keys.any():
        print("\nWARNING: Duplicate visit keys detected.")
        print(
            visit_subset.loc[duplicate_visit_keys].to_string(
                index=False
            )
        )
        raise ValueError(
            "Visit records are not unique by participant and recording start."
        )

    result = result.merge(
        visit_subset,
        on=["normalized_id", "recording_start_normalized"],
        how="left",
        validate="one_to_one"
    )

    statuses = []
    reasons = []

    for _, row in result.iterrows():
        quality_status = row.get("manifest_status")
        criterion = str(row.get("Criteria", "")).strip()

        distance = pd.to_numeric(
            pd.Series([row.get("nearest_visit_days_difference")]),
            errors="coerce"
        ).iloc[0]

        flags = []

        if pd.isna(quality_status):
            quality_status = "REVIEW_MISSING_QUALITY_RECORD"

        if str(quality_status).startswith("QUARANTINE"):
            status = quality_status
            flags.append("SIGNAL_QUALITY_QUARANTINE")

        elif criterion in ("", "nan", "None"):
            status = "REVIEW_MISSING_CLINICAL_CRITERION"
            flags.append("NO_DOCUMENTED_CRITERION")

        elif criterion == "Possible":
            status = "HOLD_POSSIBLE_CRITERION"
            flags.append("POSSIBLE_CRITERION_KEEP_SEPARATE")

        elif criterion == "Probable":
            if pd.isna(distance):
                status = "REVIEW_NO_VISIT_MATCH"
                flags.append("NO_NEAREST_VISIT_AVAILABLE")
            elif distance <= 1:
                status = "REVIEW_CLOSE_VISIT_MATCH"
                flags.append("VISIT_WITHIN_ONE_DAY")
            elif distance <= 7:
                status = "REVIEW_VISIT_WITHIN_SEVEN_DAYS"
                flags.append("MANUAL_DATE_REVIEW_REQUIRED")
            else:
                status = "REVIEW_VISIT_OVER_SEVEN_DAYS"
                flags.append("VISIT_DATE_NOT_CLOSE_ENOUGH")

        else:
            status = "REVIEW_UNKNOWN_CRITERION"
            flags.append("UNRECOGNIZED_CRITERION_VALUE")

        flags.append("NOT_APPROVED_FOR_TRAINING")

        statuses.append(status)
        reasons.append(";".join(flags))

    result["clinical_linkage_status"] = statuses
    result["clinical_review_flags"] = reasons

    # Never automatically approve training from this linkage script.
    result["training_approved"] = False

    preferred = [
        "recording_id",
        "patient_id",
        "PatientID",
        "Criteria",
        "start_time",
        "end_time",
        "nearest_visit_id",
        "nearest_visit_date",
        "nearest_visit_days_difference",
        "nearest_visit_phase",
        "nearest_visit_hoehn_yahr",
        "nearest_visit_schwab_england",
        "manifest_status",
        "calibration_status",
        "missing_percentage",
        "clinical_linkage_status",
        "clinical_review_flags",
        "training_approved"
    ]

    columns = [c for c in preferred if c in result.columns]
    remaining = [c for c in result.columns if c not in columns]

    result = result[columns + remaining]

    result.to_csv(OUTPUT, index=False)

    print("\nRecording sessions:", len(result))
    print(
        "Unique participants:",
        result["normalized_id"].nunique()
    )

    print("\nClinical criterion counts:")
    print(
        result.drop_duplicates("normalized_id")["Criteria"]
        .fillna("MISSING")
        .value_counts()
        .to_string()
    )

    print("\nLinkage status counts:")
    print(
        result["clinical_linkage_status"]
        .value_counts()
        .to_string()
    )

    print("\nRecordings without criteria:")
    print(
        result.loc[
            result["Criteria"].isna(),
            ["recording_id", "patient_id"]
        ].to_string(index=False)
    )

    print("\nRecordings without a nearest visit:")
    print(
        result.loc[
            result["nearest_visit_id"].isna(),
            ["recording_id", "patient_id"]
        ].to_string(index=False)
    )

    print("\nSaved:", OUTPUT)
    print("\nCLINICAL LINKAGE MANIFEST COMPLETED")


if __name__ == "__main__":
    main()
