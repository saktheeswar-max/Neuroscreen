
from pathlib import Path
from itertools import combinations
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq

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

OUTPUT_DIR = ROOT / "ai" / "multiclass"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = OUTPUT_DIR / "alameda_duplicate_audit.csv"

BATCH_SIZE = 100_000


def get_recording_folders():
    return sorted(
        folder for folder in RECORDINGS_ROOT.iterdir()
        if folder.is_dir()
    )


def get_parquet_files(folder):
    return sorted(folder.rglob("*.parquet"))


def hash_recording(folder):
    """
    Hash timestamp and XYZ sensor data in chronological file order.
    Ignores Parquet encoding differences, but requires matching
    row order, timestamps and sensor values.
    """
    parquet_files = get_parquet_files(folder)

    if not parquet_files:
        return None, 0

    digest = hashlib.sha256()
    total_rows = 0

    for file_path in parquet_files:
        parquet_file = pq.ParquetFile(file_path)

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["x", "y", "z", "time"]
        ):
            data = batch.to_pydict()

            x = np.asarray(data["x"], dtype=np.float32)
            y = np.asarray(data["y"], dtype=np.float32)
            z = np.asarray(data["z"], dtype=np.float32)

            # Convert timestamps consistently to nanosecond integers.
            times = data["time"]

            if len(times) and hasattr(times[0], "timestamp"):
                t = np.asarray(
                    [int(v.timestamp() * 1_000_000_000) for v in times],
                    dtype=np.int64
                )
            else:
                t = np.asarray(times, dtype=np.int64)

            # Include null masks as well as values.
            valid = (
                np.isfinite(x)
                & np.isfinite(y)
                & np.isfinite(z)
            )

            digest.update(t.tobytes())
            digest.update(valid.tobytes())

            # Replace invalid values with zero only for hashing;
            # validity mask above distinguishes missing values.
            xyz = np.column_stack([
                np.nan_to_num(x, nan=0.0),
                np.nan_to_num(y, nan=0.0),
                np.nan_to_num(z, nan=0.0)
            ]).astype(np.float32)

            digest.update(xyz.tobytes())
            total_rows += len(x)

    return digest.hexdigest(), total_rows


def main():
    print("=" * 75)
    print("ALAMEDA DATASET-WIDE DUPLICATE RECORDING AUDIT")
    print("=" * 75)

    folders = get_recording_folders()

    print(f"\nRecording folders found: {len(folders)}")
    print("Hashing sensor recordings. This may take some time...\n")

    records = []

    for index, folder in enumerate(folders, start=1):
        print(f"[{index}/{len(folders)}] {folder.name}")

        try:
            digest, rows = hash_recording(folder)

            records.append({
                "folder": folder.name,
                "hash": digest,
                "rows": rows,
                "status": "HASHED" if digest else "NO_PARQUET"
            })

            print(f"    Rows: {rows:,}")
            print(f"    Hash: {digest[:20] if digest else 'NONE'}")

        except Exception as exc:
            print(f"    ERROR: {exc}")

            records.append({
                "folder": folder.name,
                "hash": None,
                "rows": 0,
                "status": f"ERROR: {exc}"
            })

    duplicate_groups = {}

    for record in records:
        if record["hash"]:
            duplicate_groups.setdefault(record["hash"], []).append(record)

    duplicate_pairs = []

    for digest, group in duplicate_groups.items():
        if len(group) > 1:
            for a, b in combinations(group, 2):
                duplicate_pairs.append({
                    "folder_a": a["folder"],
                    "folder_b": b["folder"],
                    "rows_a": a["rows"],
                    "rows_b": b["rows"],
                    "hash": digest,
                    "result": "EXACT_FULL_RECORDING_HASH_MATCH"
                })

    import csv

    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "folder_a",
                "folder_b",
                "rows_a",
                "rows_b",
                "hash",
                "result"
            ]
        )
        writer.writeheader()
        writer.writerows(duplicate_pairs)

    print("\n" + "=" * 75)
    print("AUDIT SUMMARY")
    print("=" * 75)

    print(f"Folders found: {len(folders)}")
    print(f"Successfully hashed: {sum(r['status'] == 'HASHED' for r in records)}")
    print(f"Hash errors: {sum(r['status'].startswith('ERROR') for r in records)}")
    print(f"Duplicate pairs found: {len(duplicate_pairs)}")

    if duplicate_pairs:
        print("\nPOTENTIAL EXACT DUPLICATE GROUPS:")
        for pair in duplicate_pairs:
            print(f"\n{pair['folder_a']}")
            print(f"    == {pair['folder_b']}")

    print(f"\nReport saved to:\n{REPORT_PATH}")
    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
