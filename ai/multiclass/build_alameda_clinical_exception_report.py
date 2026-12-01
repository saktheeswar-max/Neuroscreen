
from pathlib import Path
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUDIT_DIR = (
    PROJECT_ROOT
    / "docs"
    / "dataset_audit"
    / "alameda"
)

CLINICAL_LINKAGE_FILE = (
    AUDIT_DIR
    / "alameda_clinical_linkage_manifest.csv"
)

QUALITY_MANIFEST_FILE = (
    AUDIT_DIR
    / "alameda_master_quality_manifest.csv"
)

OUTPUT_FILE = (
    AUDIT_DIR
    / "alameda_clinical_exception_report.csv"
)


# ============================================================
# REVIEW THRESHOLDS
# ============================================================

CLOSE_MATCH_DAYS = 1.0
REVIEW_WINDOW_DAYS = 7.0


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, possible_names, required=True):
    """
    Find a dataframe column using case-insensitive matching.
    """

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:
        actual = lookup.get(name.strip().lower())

        if actual is not None:
            return actual

    if required:
        raise ValueError(
            "\nRequired column not found.\n"
            f"Expected one of: {possible_names}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def classify_review(row):
    """
    Assign an administrative clinical review category.

    Priority:
    1. Existing quarantine
    2. Possible clinical criterion
    3. Missing visit date difference
    4. Recording-to-visit time difference
    """

    quality_status = str(
        row.get("quality_status", "")
    ).strip().upper()

    linkage_status = str(
        row.get("clinical_linkage_status", "")
    ).strip().upper()

    criterion = str(
        row.get("Criteria", "")
    ).strip().lower()

    days = row.get("visit_days_difference")

    # Existing quality or duplicate quarantine
    if (
        quality_status.startswith("QUARANTINE")
        or linkage_status.startswith("QUARANTINE")
    ):
        return "QUARANTINED"

    # Possible criterion must remain on hold
    if criterion == "possible":
        return "HOLD_POSSIBLE"

    # Missing date difference
    if pd.isna(days):
        return "REVIEW_MISSING_VISIT_DATE"

    days = abs(float(days))

    if days <= CLOSE_MATCH_DAYS:
        return "CLOSE_MATCH"

    if days <= REVIEW_WINDOW_DAYS:
        return "REVIEW_1_TO_7_DAYS"

    return "REVIEW_OVER_7_DAYS"


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 75)
    print("ALAMEDA CLINICAL EXCEPTION REPORT")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. CHECK INPUT FILES
    # --------------------------------------------------------

    if not CLINICAL_LINKAGE_FILE.exists():
        raise FileNotFoundError(
            f"\nClinical linkage file not found:\n"
            f"{CLINICAL_LINKAGE_FILE}"
        )

    if not QUALITY_MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"\nQuality manifest file not found:\n"
            f"{QUALITY_MANIFEST_FILE}"
        )

    # --------------------------------------------------------
    # 2. LOAD CSV FILES
    # --------------------------------------------------------

    clinical = pd.read_csv(
        CLINICAL_LINKAGE_FILE
    )

    quality = pd.read_csv(
        QUALITY_MANIFEST_FILE
    )

    print(
        f"\nClinical linkage rows: {len(clinical)}"
    )

    print(
        f"Quality manifest rows: {len(quality)}"
    )

    # --------------------------------------------------------
    # 3. IDENTIFY CLINICAL COLUMNS
    # --------------------------------------------------------

    clinical_record_col = find_column(
        clinical,
        [
            "recording_id",
            "recording_folder"
        ]
    )

    clinical_days_col = find_column(
        clinical,
        [
            "nearest_visit_days_difference",
            "days_difference",
            "visit_days_difference"
        ]
    )

    clinical_visit_id_col = find_column(
        clinical,
        [
            "nearest_visit_id",
            "visit_id"
        ]
    )

    clinical_visit_date_col = find_column(
        clinical,
        [
            "nearest_visit_date",
            "visit_date"
        ]
    )

    clinical_status_col = find_column(
        clinical,
        [
            "clinical_linkage_status",
            "linkage_status"
        ],
        required=False
    )

    clinical_criterion_col = find_column(
        clinical,
        [
            "Criteria",
            "criterion",
            "clinical_criterion"
        ],
        required=False
    )

    # --------------------------------------------------------
    # 4. IDENTIFY QUALITY COLUMNS
    # --------------------------------------------------------

    quality_record_col = find_column(
        quality,
        [
            "recording_id",
            "recording_folder"
        ]
    )

    # IMPORTANT:
    # Your actual manifest uses "manifest_status".
    # Do not assume it contains "quality_status".

    quality_status_col = find_column(
        quality,
        [
            "quality_status",
            "manifest_status",
            "status",
            "recording_status"
        ]
    )

    quality_description_col = find_column(
        quality,
        [
            "quality"
        ],
        required=False
    )

    # --------------------------------------------------------
    # 5. PREPARE CLINICAL DATA
    # --------------------------------------------------------

    clinical = clinical.copy()

    clinical["recording_id"] = (
        clinical[clinical_record_col]
        .astype(str)
        .str.strip()
    )

    clinical["visit_days_difference"] = (
        pd.to_numeric(
            clinical[clinical_days_col],
            errors="coerce"
        ).abs()
    )

    clinical["nearest_visit_id"] = (
        clinical[clinical_visit_id_col]
    )

    clinical["nearest_visit_date"] = (
        clinical[clinical_visit_date_col]
    )

    if clinical_status_col is not None:
        clinical["clinical_linkage_status"] = (
            clinical[clinical_status_col]
            .fillna("")
            .astype(str)
            .str.strip()
        )
    else:
        clinical["clinical_linkage_status"] = ""

    if clinical_criterion_col is not None:
        clinical["Criteria"] = (
            clinical[clinical_criterion_col]
            .fillna("")
            .astype(str)
            .str.strip()
        )
    else:
        clinical["Criteria"] = ""

    # --------------------------------------------------------
    # 6. PREPARE QUALITY DATA
    # --------------------------------------------------------

    quality = quality.copy()

    quality["recording_id"] = (
        quality[quality_record_col]
        .astype(str)
        .str.strip()
    )

    quality["quality_status"] = (
        quality[quality_status_col]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if quality_description_col is not None:
        quality["quality_description"] = (
            quality[quality_description_col]
            .fillna("")
            .astype(str)
            .str.strip()
        )
    else:
        quality["quality_description"] = ""

    # Keep only the columns needed for this report
    quality_subset = quality[
        [
            "recording_id",
            "quality_status",
            "quality_description"
        ]
    ].copy()

    # Each recording should have one quality-manifest row
    duplicate_quality_ids = (
        quality_subset["recording_id"]
        .duplicated(keep=False)
    )

    if duplicate_quality_ids.any():
        duplicate_ids = (
            quality_subset.loc[
                duplicate_quality_ids,
                "recording_id"
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "\nDuplicate recording IDs found in quality manifest:\n"
            f"{duplicate_ids}"
        )

    # --------------------------------------------------------
    # 7. MERGE CLINICAL AND QUALITY DATA
    # --------------------------------------------------------

    report = clinical.merge(
        quality_subset,
        on="recording_id",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    report["quality_manifest_match"] = (
        report["_merge"].map({
            "both": True,
            "left_only": False,
            "right_only": False
        })
    )

    report.drop(
        columns=["_merge"],
        inplace=True
    )

    report["quality_status"] = (
        report["quality_status"]
        .fillna("NOT_FOUND")
    )

    report["quality_description"] = (
        report["quality_description"]
        .fillna("")
    )

    # --------------------------------------------------------
    # 8. CLASSIFY EACH RECORDING
    # --------------------------------------------------------

    report["review_category"] = report.apply(
        classify_review,
        axis=1
    )

    # --------------------------------------------------------
    # 9. SELECT OUTPUT COLUMNS
    # --------------------------------------------------------

    preferred_columns = [
        "recording_id",
        "patient_id",
        "Criteria",
        "nearest_visit_id",
        "nearest_visit_date",
        "visit_days_difference",
        "clinical_HoehnYahr",
        "clinical_UPDRS_3_total",
        "motor_assessment_available",
        "quality_status",
        "quality_description",
        "quality_manifest_match",
        "clinical_linkage_status",
        "review_category"
    ]

    output_columns = [
        column
        for column in preferred_columns
        if column in report.columns
    ]

    report = report[output_columns].copy()

    # --------------------------------------------------------
    # 10. SORT REPORT
    # --------------------------------------------------------

    report = report.sort_values(
        by=[
            "review_category",
            "recording_id"
        ],
        na_position="last"
    )

    # --------------------------------------------------------
    # 11. SAVE REPORT
    # --------------------------------------------------------

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 12. DISPLAY SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("REVIEW CATEGORY COUNTS")
    print("=" * 75)

    print(
        report["review_category"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("QUALITY STATUS COUNTS")
    print("=" * 75)

    print(
        report["quality_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("QUALITY MANIFEST MATCH")
    print("=" * 75)

    print(
        report["quality_manifest_match"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("CLINICAL EXCEPTION REPORT")
    print("=" * 75)

    print(
        report.to_string(index=False)
    )

    # --------------------------------------------------------
    # 13. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("REPORT SUMMARY")
    print("=" * 75)

    print(
        f"Total recording sessions: {len(report)}"
    )

    print(
        "Sessions with quality manifest match: "
        f"{int(report['quality_manifest_match'].sum())}"
    )

    print(
        "Sessions without quality manifest match: "
        f"{int((~report['quality_manifest_match']).sum())}"
    )

    print(
        "\nSaved report:"
    )

    print(OUTPUT_FILE)

    print("\n" + "=" * 75)
    print("CLINICAL EXCEPTION REPORT COMPLETED")
    print("=" * 75)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
