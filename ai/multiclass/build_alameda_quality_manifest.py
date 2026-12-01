
from pathlib import Path
import csv
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

AUDIT_DIR = ROOT / "docs" / "dataset_audit" / "alameda"

QUALITY_FILE = AUDIT_DIR / "alameda_final_recording_quality.csv"
DUPLICATE_FILE = AUDIT_DIR / "alameda_duplicate_audit.csv"
MISSING_FILE = AUDIT_DIR / "alameda_missing_value_audit.csv"
PATTERN_FILE = AUDIT_DIR / "alameda_missing_pattern_report.csv"

RECORDINGS_ROOT = (
    ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

OUTPUT_FILE = AUDIT_DIR / "alameda_master_quality_manifest.csv"


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing audit file: {path}")

    return pd.read_csv(path)


def folder_from_path(value):
    return Path(str(value)).parent.name


def load_calibration(folder_name):
    folder = RECORDINGS_ROOT / folder_name
    metadata_files = list(folder.glob("*.json"))

    if not metadata_files:
        return "UNKNOWN"

    results = []

    for metadata_file in metadata_files:
        try:
            data = json.loads(
                metadata_file.read_text(encoding="utf-8")
            )

            value = data.get("CalibOK")

            if value is not None:
                results.append(int(value))

        except Exception as exc:
            print(f"Metadata warning: {metadata_file.name}: {exc}")

    if not results:
        return "UNKNOWN"

    if any(value == 0 for value in results):
        return "FAIL"

    if all(value == 1 for value in results):
        return "PASS"

    return "UNKNOWN"


def main():
    print("=" * 75)
    print("ALAMEDA MASTER QUALITY MANIFEST")
    print("=" * 75)

    quality = read_csv(QUALITY_FILE)
    duplicates = read_csv(DUPLICATE_FILE)
    missing = read_csv(MISSING_FILE)
    patterns = read_csv(PATTERN_FILE)

    print(f"\nQuality records: {len(quality)}")
    print(f"Duplicate records: {len(duplicates)}")
    print(f"Missing-value rows: {len(missing)}")
    print(f"Missing-pattern rows: {len(patterns)}")

    # Build a set of all folders involved in confirmed duplicate pairs.
    duplicate_folders = set()

    for _, row in duplicates.iterrows():
        for column in ["folder_a", "folder_b"]:
            if column in duplicates.columns and pd.notna(row[column]):
                duplicate_folders.add(str(row[column]))

    # Aggregate file-level missing-value information by recording.
    missing["recording"] = missing["file"].apply(folder_from_path)

    missing_summary = (
        missing.groupby("recording")
        .agg(
            missing_file_count=("file", "nunique"),
            mean_file_missing_percentage=("missing_percentage", "mean"),
            maximum_file_missing_percentage=("missing_percentage", "max"),
            total_arrow_nulls=("arrow_nulls", "sum"),
            total_nonfinite_values=("nonfinite_nonnull", "sum")
        )
        .reset_index()
    )

    # Aggregate missing-pattern information by recording.
    patterns["recording"] = patterns["file"].apply(folder_from_path)

    pattern_summary = (
        patterns.groupby("recording")
        .agg(
            pattern_file_count=("file", "nunique"),
            maximum_missing_run_seconds=("longest_missing_run_seconds", "max"),
            negative_timestamp_steps=("negative_timestamp_steps", "sum"),
            duplicate_timestamp_steps_in_files=("duplicate_timestamp_steps", "sum"),
            all_xyz_masks_identical=("xyz_missing_masks_identical", "all")
        )
        .reset_index()
    )

    manifest = quality.copy()

    manifest = manifest.merge(
        missing_summary,
        on="recording",
        how="left"
    )

    manifest = manifest.merge(
        pattern_summary,
        on="recording",
        how="left"
    )

    statuses = []
    reasons = []
    calibration_results = []

    for _, row in manifest.iterrows():
        folder = str(row["recording"])

        calibration = load_calibration(folder)
        calibration_results.append(calibration)

        flags = []

        if folder in duplicate_folders:
            flags.append("CONFIRMED_EXACT_DUPLICATE")

        if calibration == "FAIL":
            flags.append("CALIBRATION_FAILURE")

        if float(row["missing_percentage"]) > 80:
            flags.append("VERY_HIGH_MISSING_DATA")

        if int(row["negative_intervals"]) > 0:
            flags.append("NEGATIVE_TIMESTAMP_INTERVALS")

        if int(row["irregular_intervals"]) > 0:
            flags.append("IRREGULAR_TIMESTAMP_INTERVALS")

        if int(row["null_timestamp_rows"]) > 0:
            flags.append("NULL_TIMESTAMPS")

        if calibration == "UNKNOWN":
            flags.append("CALIBRATION_NOT_VERIFIED")

        if folder in duplicate_folders:
            status = "QUARANTINE_DUPLICATE"
        elif calibration == "FAIL":
            status = "QUARANTINE_CALIBRATION"
        elif float(row["missing_percentage"]) > 80:
            status = "QUARANTINE_SIGNAL_QUALITY"
        elif (
            int(row["negative_intervals"]) > 0
            or int(row["irregular_intervals"]) > 0
            or int(row["null_timestamp_rows"]) > 0
        ):
            status = "QUARANTINE_TIMESTAMP_QUALITY"
        else:
            status = "REVIEW_ACCEPTANCE"

        # Clinical linkage has not yet been fully approved.
        flags.append("REVIEW_CLINICAL_MATCH")

        statuses.append(status)
        reasons.append(";".join(flags))

    manifest["calibration_status"] = calibration_results
    manifest["manifest_status"] = statuses
    manifest["review_flags"] = reasons

    # No recording is automatically approved for model training.
    manifest["training_approved"] = False

    # Preserve the original folder name as the recording identifier.
    manifest["recording_id"] = manifest["recording"]

    # Put important decision fields first.
    preferred = [
        "recording_id",
        "recording",
        "quality",
        "manifest_status",
        "review_flags",
        "calibration_status",
        "training_approved",
        "missing_percentage",
        "valid_rows",
        "missing_rows",
        "longest_valid_run_seconds",
        "valid_512_windows",
        "duplicate_timestamps",
        "irregular_intervals",
        "negative_intervals",
        "missing_file_count",
        "mean_file_missing_percentage",
        "maximum_file_missing_percentage",
        "maximum_missing_run_seconds",
        "total_arrow_nulls",
        "total_nonfinite_values",
        "all_xyz_masks_identical",
        "first_timestamp",
        "last_timestamp"
    ]

    columns = [c for c in preferred if c in manifest.columns]
    remaining = [c for c in manifest.columns if c not in columns]
    manifest = manifest[columns + remaining]

    manifest.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 75)
    print("MANIFEST SUMMARY")
    print("=" * 75)

    print("\nStatus counts:")
    print(manifest["manifest_status"].value_counts().to_string())

    print("\nCalibration counts:")
    print(manifest["calibration_status"].value_counts().to_string())

    print("\nDuplicate folders:")
    for folder in sorted(duplicate_folders):
        print(" -", folder)

    print("\nTraining-approved recordings:")
    print(int(manifest["training_approved"].sum()))

    print("\nSaved manifest:")
    print(OUTPUT_FILE)

    print("\nMANIFEST GENERATION COMPLETED")


if __name__ == "__main__":
    main()
