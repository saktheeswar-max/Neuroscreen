
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RECORDINGS_ROOT = (
    ROOT
    / "data"
    / "external"
    / "parkinsons_alameda"
    / "extracted"
    / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

TARGETS = [
    "16_RegeBiT_unknownpos_066996_2023-07-21_2023-07-28",
    "14_sTeravEl_right_wrist_066996_2023-07-21_2023-07-28",
]

KEYWORDS = [
    "patient",
    "filename",
    "start",
    "end",
    "sample",
    "calib",
    "read",
    "device",
    "serial",
    "position",
    "wear",
    "record",
]


def main():

    print("=" * 75)
    print("ALAMEDA DUPLICATE RECORDING METADATA INVESTIGATION")
    print("=" * 75)

    for target in TARGETS:

        print(f"\n\nTARGET FOLDER: {target}")
        print("-" * 75)

        folder = RECORDINGS_ROOT / target

        if not folder.exists():
            print("ERROR: Folder not found!")
            continue

        json_files = list(folder.glob("*.json"))

        if not json_files:
            print("No JSON files found in this folder.")
            continue

        for json_file in json_files:

            print(f"\nJSON FILE: {json_file.name}")

            try:
                with open(
                    json_file,
                    "r",
                    encoding="utf-8-sig"
                ) as file:

                    data = json.load(file)

                if isinstance(data, dict):

                    for key, value in data.items():

                        if any(
                            keyword in key.casefold()
                            for keyword in KEYWORDS
                        ):
                            print(f"{key}: {value}")

                    print("\nComplete JSON structure:")
                    print(json.dumps(data, indent=2, default=str))

                else:
                    print(json.dumps(data, indent=2, default=str))

            except Exception as error:
                print(f"Could not read JSON: {error}")

    print("\n" + "=" * 75)
    print("METADATA INVESTIGATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
