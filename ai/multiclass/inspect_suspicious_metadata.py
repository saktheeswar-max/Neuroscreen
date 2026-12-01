
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
)

SUSPICIOUS_IDS = {
    "aviverep",
    "unthylan",
    "atryponi",
    "raircica",
    "steravel",
    "umustrop",
}

IMPORTANT_FIELDS = [
    "Filename",
    "Device",
    "DeviceID",
    "SampleRate",
    "ReadOK",
    "CalibOK",
    "StartTime",
    "EndTime",
    "WearTime(days)",
    "NumInterrupts",
    "MADg(mg)",
    "Tmed",
    "Tmin",
    "Tmax",
    "patient_id",
]

print("=" * 80)
print("SUSPICIOUS ALAMEDA METADATA INSPECTION")
print("=" * 80)

json_files = list(DATA_DIR.rglob("*.json"))

found = 0

for path in json_files:

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            continue

        patient_id = str(
            data.get("patient_id", "")
        ).strip()

        if patient_id.casefold() not in SUSPICIOUS_IDS:
            continue

        found += 1

        print("\n" + "-" * 80)
        print("PATIENT:", patient_id)
        print("METADATA FILE:", path)
        print("-" * 80)

        for field in IMPORTANT_FIELDS:

            if field in data:
                print(f"{field}: {data[field]}")

        print("\nALL METADATA KEYS:")

        for key in sorted(data.keys()):
            print(" -", key)

    except Exception as error:

        print("ERROR:", path)
        print(error)

print("\n" + "=" * 80)
print("INSPECTION COMPLETED")
print("Matching metadata records:", found)
print("=" * 80)
