
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CLINICAL_DIR = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "Clinical Annotations"
)

TARGET_FILE = CLINICAL_DIR / "ALAMEDA-pd-pilot-target-vars.xlsx"
REFERENCE_FILE = CLINICAL_DIR / "ALAMEDA-pd-pilot-question-reference.xlsx"
CRF_FILE = CLINICAL_DIR / "ALAMEDA-CRF-PD-Pilot.xlsx"

OUTPUT_DIR = ROOT / "ai" / "multiclass"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 75)
    print("ALAMEDA CLINICAL CRITERIA EXTRACTION")
    print("=" * 75)

    target = pd.read_excel(TARGET_FILE, sheet_name="tblPatients")
    crf = pd.read_excel(CRF_FILE, sheet_name="Patients")

    print("\n1. COMPLETE TARGET PATIENT CRITERIA")
    print("-" * 75)

    columns = [
        c for c in [
            "PatientID", "RandomID", "Criteria",
            "Age_onset", "Age_dopa_onset",
            "Initial_Symptom", "Side_onset"
        ] if c in target.columns
    ]

    print(target[columns].to_string(index=False))

    print("\n2. CRITERIA COUNTS")
    print("-" * 75)

    print(
        target["Criteria"]
        .fillna("MISSING")
        .astype(str)
        .value_counts()
        .to_string()
    )

    print("\n3. PATIENTS IN TARGET WORKBOOK BUT NOT CRF")
    print("-" * 75)

    target_ids = set(
        target["RandomID"].dropna().astype(str).str.strip().str.casefold()
    )

    crf_ids = set(
        crf["RandomID"].dropna().astype(str).str.strip().str.casefold()
    )

    print("Target-only IDs:", sorted(target_ids - crf_ids))
    print("CRF-only IDs:", sorted(crf_ids - target_ids))

    print("\n4. QUESTION REFERENCE: CRITERIA DEFINITION")
    print("-" * 75)

    reference = pd.read_excel(REFERENCE_FILE)

    mask = reference.astype(str).apply(
        lambda col: col.str.contains(
            "criteria", case=False, na=False
        )
    ).any(axis=1)

    matches = reference.loc[mask]

    if len(matches):
        print(matches.to_string(index=False))
    else:
        print("No row containing 'criteria' was found.")
        print("Inspecting rows mentioning diagnosis or inclusion:")
        mask = reference.astype(str).apply(
            lambda col: col.str.contains(
                "diagnos|inclusion|probable|possible",
                case=False,
                na=False,
                regex=True
            )
        ).any(axis=1)
        print(reference.loc[mask].to_string(index=False))

    output = OUTPUT_DIR / "alameda_clinical_criteria.csv"
    target[columns].to_csv(output, index=False)

    print("\nSaved:", output)
    print("\nEXTRACTION COMPLETED")


if __name__ == "__main__":
    main()
