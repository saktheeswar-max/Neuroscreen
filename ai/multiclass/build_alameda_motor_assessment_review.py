
from pathlib import Path
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLINICAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
    / "Clinical Annotations"
)

WORKBOOK = CLINICAL_DIR / "ALAMEDA-CRF-PD-Pilot.xlsx"

AUDIT_DIR = (
    PROJECT_ROOT
    / "docs"
    / "dataset_audit"
    / "alameda"
)

LINKAGE_FILE = (
    AUDIT_DIR / "alameda_clinical_linkage_manifest.csv"
)

OUTPUT_FILE = (
    AUDIT_DIR / "alameda_motor_assessment_review.csv"
)

RECONCILIATION_FILE = (
    AUDIT_DIR / "alameda_clinical_visit_reconciliation.csv"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates, required=True):

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        found = lookup.get(candidate.strip().lower())

        if found is not None:
            return found

    if required:
        raise ValueError(
            f"Could not find any of these columns: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def normalize_pid(series):
    """
    Normalize participant IDs without silently
    converting missing IDs into valid participants.
    """
    return pd.to_numeric(series, errors="coerce")


def normalize_date(series):
    """
    Normalize dates to calendar dates.

    Time components are removed because the clinical
    composite key is based on PID, VisitDate and Phase.
    """
    return pd.to_datetime(
        series,
        errors="coerce"
    ).dt.normalize()


def normalize_phase(series):
    return (
        series
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )


def require_unique(df, columns, label):

    duplicate_mask = df.duplicated(
        subset=columns,
        keep=False
    )

    if duplicate_mask.any():

        duplicates = df.loc[
            duplicate_mask,
            columns
        ]

        raise ValueError(
            f"\nDuplicate matching keys found in {label}:\n"
            f"{duplicates.to_string(index=False)}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("ALAMEDA CORRECTED MOTOR ASSESSMENT REVIEW")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. CHECK INPUT FILES
    # --------------------------------------------------------

    for path in [
        WORKBOOK,
        LINKAGE_FILE
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"\nRequired file not found:\n{path}"
            )

    # --------------------------------------------------------
    # 2. LOAD ORIGINAL CLINICAL WORKBOOK
    # --------------------------------------------------------

    visits = pd.read_excel(
        WORKBOOK,
        sheet_name="Visits"
    )

    updrs = pd.read_excel(
        WORKBOOK,
        sheet_name="UPDRS_3"
    )

    linkage = pd.read_csv(
        LINKAGE_FILE
    )

    print("\nINPUT RECORD COUNTS")
    print("-" * 75)

    print("Visits records:", len(visits))
    print("UPDRS III records:", len(updrs))
    print("Wearable recording sessions:", len(linkage))

    # --------------------------------------------------------
    # 3. IDENTIFY REQUIRED COLUMNS
    # --------------------------------------------------------

    visit_id_v = find_column(
        visits,
        ["VisitID"]
    )

    pid_v = find_column(
        visits,
        ["PID"]
    )

    date_v = find_column(
        visits,
        ["VisitDate"]
    )

    phase_v = find_column(
        visits,
        ["Phase"]
    )

    visit_id_u = find_column(
        updrs,
        ["VisitID"]
    )

    pid_u = find_column(
        updrs,
        ["PID"]
    )

    date_u = find_column(
        updrs,
        ["VisitDate"]
    )

    phase_u = find_column(
        updrs,
        ["Phase"]
    )

    recording_col = find_column(
        linkage,
        [
            "recording_id",
            "recording_folder",
            "filename"
        ]
    )

    nearest_visit_col = find_column(
        linkage,
        [
            "nearest_visit_id",
            "visit_id"
        ]
    )

    # --------------------------------------------------------
    # 4. PREPARE VISITS DATA
    # --------------------------------------------------------

    visits = visits.copy()

    visits["visit_key_pid"] = normalize_pid(
        visits[pid_v]
    )

    visits["visit_key_date"] = normalize_date(
        visits[date_v]
    )

    visits["visit_key_phase"] = normalize_phase(
        visits[phase_v]
    )

    visits["visits_visit_id"] = visits[visit_id_v]

    visits["clinical_PID"] = visits[pid_v]

    visits["clinical_VisitDate"] = visits[date_v]

    visits["clinical_Phase"] = visits[phase_v]

    # Check unique VisitIDs in Visits
    if visits["visits_visit_id"].duplicated().any():
        raise ValueError(
            "Duplicate VisitIDs found in Visits sheet."
        )

    # Check unique composite keys
    require_unique(
        visits,
        [
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase"
        ],
        "Visits sheet"
    )

    # --------------------------------------------------------
    # 5. PREPARE UPDRS III DATA
    # --------------------------------------------------------

    updrs = updrs.copy()

    updrs["visit_key_pid"] = normalize_pid(
        updrs[pid_u]
    )

    updrs["visit_key_date"] = normalize_date(
        updrs[date_u]
    )

    updrs["visit_key_phase"] = normalize_phase(
        updrs[phase_u]
    )

    updrs["updrs_visit_id"] = updrs[visit_id_u]

    updrs["updrs_PID"] = updrs[pid_u]

    updrs["updrs_VisitDate"] = updrs[date_u]

    updrs["updrs_Phase"] = updrs[phase_u]

    if updrs["updrs_visit_id"].duplicated().any():
        print(
            "\nWARNING: Duplicate VisitIDs exist in UPDRS_3."
        )

    require_unique(
        updrs,
        [
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase"
        ],
        "UPDRS_3 sheet"
    )

    # --------------------------------------------------------
    # 6. CREATE FULL WORKBOOK RECONCILIATION
    # --------------------------------------------------------

    reconciliation = visits[
        [
            "visits_visit_id",
            "clinical_PID",
            "clinical_VisitDate",
            "clinical_Phase",
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase"
        ]
    ].merge(
        updrs[
            [
                "updrs_visit_id",
                "updrs_PID",
                "updrs_VisitDate",
                "updrs_Phase",
                "visit_key_pid",
                "visit_key_date",
                "visit_key_phase"
            ]
        ],
        on=[
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase"
        ],
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    reconciliation["composite_match_status"] = (
        reconciliation["_merge"].map({
            "both": "MATCHED",
            "left_only": "NO_UPDRS_MATCH",
            "right_only": "NO_VISITS_MATCH"
        })
    )

    reconciliation["visit_id_agrees"] = (
        reconciliation["visits_visit_id"]
        == reconciliation["updrs_visit_id"]
    )

    reconciliation.drop(
        columns=["_merge"],
        inplace=True
    )

    # --------------------------------------------------------
    # 7. PREPARE RECORDING LINKAGE
    # --------------------------------------------------------

    linkage = linkage.copy()

    linkage["recording_id"] = (
        linkage[recording_col]
        .astype(str)
        .str.strip()
    )

    linkage["nearest_visit_id"] = pd.to_numeric(
        linkage[nearest_visit_col],
        errors="coerce"
    )

    if linkage["recording_id"].duplicated().any():
        raise ValueError(
            "Duplicate recording IDs found in linkage manifest."
        )

    # --------------------------------------------------------
    # 8. LINK RECORDINGS TO VISITS SHEET
    # --------------------------------------------------------

    visits_for_merge = visits[
        [
            "visits_visit_id",
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase",
            "clinical_PID",
            "clinical_VisitDate",
            "clinical_Phase"
        ]
    ].copy()

    recording_review = linkage.merge(
        visits_for_merge,
        left_on="nearest_visit_id",
        right_on="visits_visit_id",
        how="left",
        validate="many_to_one",
        indicator="visits_match"
    )

    recording_review["visits_match_status"] = (
        recording_review["visits_match"].map({
            "both": "VISITS_MATCHED",
            "left_only": "NO_VISITS_MATCH"
        })
    )

    recording_review.drop(
        columns=["visits_match"],
        inplace=True
    )

    # --------------------------------------------------------
    # 9. MATCH UPDRS USING COMPOSITE KEY
    # --------------------------------------------------------

    updrs_columns = [
        col for col in updrs.columns
        if col not in [
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase"
        ]
    ]

    updrs_for_merge = updrs[
        [
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase"
        ] + updrs_columns
    ].copy()

    recording_review = recording_review.merge(
        updrs_for_merge,
        on=[
            "visit_key_pid",
            "visit_key_date",
            "visit_key_phase"
        ],
        how="left",
        validate="many_to_one",
        indicator="updrs_match"
    )

    recording_review["motor_assessment_status"] = (
        recording_review["updrs_match"].map({
            "both": "MATCHED_COMPOSITE_KEY",
            "left_only": "NO_UPDRS_COMPOSITE_MATCH"
        })
    )

    # If there is no Visits match, the motor match is not valid
    recording_review.loc[
        recording_review["visits_match_status"]
        == "NO_VISITS_MATCH",
        "motor_assessment_status"
    ] = "NO_VISITS_MATCH"

    # --------------------------------------------------------
    # 10. CHECK VISIT ID DISAGREEMENTS
    # --------------------------------------------------------

    recording_review["visit_id_agrees"] = (
        recording_review["visits_visit_id"]
        == recording_review["updrs_visit_id"]
    )

    recording_review["visit_id_comparison"] = "NOT_COMPARABLE"

    matched = (
        recording_review["motor_assessment_status"]
        == "MATCHED_COMPOSITE_KEY"
    )

    recording_review.loc[
        matched & recording_review["visit_id_agrees"],
        "visit_id_comparison"
    ] = "VISIT_ID_AGREES"

    recording_review.loc[
        matched & ~recording_review["visit_id_agrees"],
        "visit_id_comparison"
    ] = "VISIT_ID_DISAGREES_COMPOSITE_MATCH"

    recording_review.drop(
        columns=["updrs_match"],
        inplace=True
    )

    # --------------------------------------------------------
    # 11. SET MOTOR ASSESSMENT AVAILABILITY
    # --------------------------------------------------------

    recording_review["motor_assessment_available"] = (
        recording_review["motor_assessment_status"]
        == "MATCHED_COMPOSITE_KEY"
    )

    # --------------------------------------------------------
    # 12. SELECT IMPORTANT OUTPUT COLUMNS
    # --------------------------------------------------------

    preferred_columns = [
        "recording_id",
        "patient_id",
        "Criteria",
        "nearest_visit_id",
        "visits_visit_id",
        "clinical_PID",
        "clinical_VisitDate",
        "clinical_Phase",
        "updrs_visit_id",
        "updrs_PID",
        "updrs_VisitDate",
        "updrs_Phase",
        "clinical_HoehnYahr",
        "clinical_SchwabEngland",
        "UPDRS_3_total",
        "motor_assessment_available",
        "visits_match_status",
        "motor_assessment_status",
        "visit_id_agrees",
        "visit_id_comparison"
    ]

    # Rename UPDRS clinical values consistently
    if "UPDRS_3_total" in recording_review.columns:
        recording_review.rename(
            columns={
                "UPDRS_3_total": "clinical_UPDRS_3_total"
            },
            inplace=True
        )

    if "clinical_UPDRS_3_total" in recording_review.columns:
        preferred_columns[
            preferred_columns.index("UPDRS_3_total")
        ] = "clinical_UPDRS_3_total"

    output_columns = [
        col for col in preferred_columns
        if col in recording_review.columns
    ]

    result = recording_review[output_columns].copy()

    # --------------------------------------------------------
    # 13. SAVE REPORTS
    # --------------------------------------------------------

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    reconciliation.to_csv(
        RECONCILIATION_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 14. DISPLAY WORKBOOK RECONCILIATION
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("ORIGINAL WORKBOOK COMPOSITE-KEY RECONCILIATION")
    print("=" * 75)

    print(
        reconciliation[
            "composite_match_status"
        ].value_counts().to_string()
    )

    matched_reconciliation = reconciliation[
        reconciliation["composite_match_status"] == "MATCHED"
    ]

    print(
        "\nMatched records where VisitIDs disagree:",
        int(
            (
                ~matched_reconciliation["visit_id_agrees"]
            ).sum()
        )
    )

    print("\nUNMATCHED ORIGINAL CLINICAL RECORDS")

    unmatched = reconciliation[
        reconciliation["composite_match_status"] != "MATCHED"
    ]

    if unmatched.empty:
        print("None")
    else:
        print(
            unmatched.to_string(index=False)
        )

    # --------------------------------------------------------
    # 15. DISPLAY RECORDING-LEVEL MOTOR LINKAGE
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("RECORDING-LEVEL MOTOR ASSESSMENT STATUS")
    print("=" * 75)

    print(
        result[
            "motor_assessment_status"
        ].value_counts(dropna=False).to_string()
    )

    print("\nVISIT ID COMPARISON")

    print(
        result[
            "visit_id_comparison"
        ].value_counts(dropna=False).to_string()
    )

    print("\nRECORDING REVIEW TABLE")

    print(
        result.to_string(index=False)
    )

    # --------------------------------------------------------
    # 16. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print(
        "Recording sessions:",
        len(result)
    )

    print(
        "Sessions with composite-key UPDRS match:",
        int(result["motor_assessment_available"].sum())
    )

    print(
        "Sessions without composite-key UPDRS match:",
        int((~result["motor_assessment_available"]).sum())
    )

    print(
        "\nSaved recording review:",
        OUTPUT_FILE
    )

    print(
        "Saved full clinical reconciliation:",
        RECONCILIATION_FILE
    )

    print("\n" + "=" * 75)
    print("CORRECTED MOTOR ASSESSMENT REVIEW COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
