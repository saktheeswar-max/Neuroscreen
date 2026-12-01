
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]

RECORDING_ROOT = (
    ROOT / "data" / "external" / "parkinsons_alameda"
    / "extracted" / "PD GeneActiv Dataset"
    / "GeneActiv Recordings"
)

OUTPUT_DIR = ROOT / "docs" / "dataset_audit" / "alameda"

OUTPUT_FILE = (
    OUTPUT_DIR / "alameda_signal_characteristics.csv"
)

CANDIDATES = [
    "2_atRYpONi_right_wrist_M6_2023-05-08",
    "13_UnTHYLAN_right_wrist_066532_2023-02-13_2023-02-20",
    "4_UMustRop_left_wrist_M3_2023-02-02",
    "4_UMustRop_left_wrist_M6_2023-06-14",
    "4_UMustRop_right_wrist_066538_2023-10-06_2023-10-13",
    "7_EnTenTiO_right_wrist_M3_2023-01-27",
    "8_ASKildeC_right_wrist_M3_2023-02-10",
]

BATCH_SIZE = 250_000
AXES = ["x", "y", "z"]


class SignalAccumulator:

    def __init__(self):

        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0

        self.minimum = np.inf
        self.maximum = -np.inf

        self.flat_pairs = 0
        self.previous_value = None

        self.abs_values = []

        self.nan_count = 0
        self.inf_count = 0

    def update(self, values):

        values = values.astype(np.float64, copy=False)

        finite = np.isfinite(values)

        self.nan_count += int(np.isnan(values).sum())
        self.inf_count += int(np.isinf(values).sum())

        values = values[finite]

        if len(values) == 0:
            return

        self.count += len(values)

        self.total += float(np.sum(values))
        self.total_sq += float(np.sum(values * values))

        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))

        # Count consecutive identical values, including batch boundaries.
        if self.previous_value is not None:
            self.flat_pairs += int(values[0] == self.previous_value)

        if len(values) > 1:
            self.flat_pairs += int(
                np.count_nonzero(values[1:] == values[:-1])
            )

        self.previous_value = float(values[-1])

        # Bounded reservoir-like sample for approximate percentiles.
        # Deterministic stride sampling avoids retaining the entire signal.
        step = max(1, len(values) // 1000)
        self.abs_values.extend(np.abs(values[::step]).tolist())

        if len(self.abs_values) > 100_000:
            self.abs_values = self.abs_values[-100_000:]

    def result(self):

        if self.count == 0:
            return {}

        mean = self.total / self.count

        variance = max(
            0.0,
            self.total_sq / self.count - mean * mean
        )

        std = np.sqrt(variance)

        percentiles = np.percentile(
            self.abs_values,
            [50, 95, 99, 99.9]
        )

        return {
            "valid_samples": self.count,
            "mean": mean,
            "std": std,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "range": self.maximum - self.minimum,
            "flat_adjacent_pairs": self.flat_pairs,
            "flat_pair_percentage": (
                100 * self.flat_pairs / max(1, self.count - 1)
            ),
            "abs_p50_sampled": percentiles[0],
            "abs_p95_sampled": percentiles[1],
            "abs_p99_sampled": percentiles[2],
            "abs_p999_sampled": percentiles[3],
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
        }


def audit_recording(recording_id):

    folder = RECORDING_ROOT / recording_id

    if not folder.exists():
        raise FileNotFoundError(folder)

    files = sorted(folder.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(folder)

    print(f"\nAuditing: {recording_id}")

    accumulators = {
        axis: SignalAccumulator()
        for axis in AXES
    }

    for file_path in files:

        print("  Reading:", file_path.name)

        parquet = pq.ParquetFile(file_path)

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=AXES,
        ):

            for axis in AXES:

                array = batch.column(
                    batch.schema.get_field_index(axis)
                )

                values = array.to_numpy(
                    zero_copy_only=False
                )

                accumulators[axis].update(values)

    rows = []

    for axis in AXES:

        stats = accumulators[axis].result()

        rows.append({
            "recording_id": recording_id,
            "axis": axis,
            **stats,
        })

    return rows


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for recording_id in CANDIDATES:

        all_rows.extend(
            audit_recording(recording_id)
        )

    output = pd.DataFrame(all_rows)

    output.to_csv(OUTPUT_FILE, index=False)

    print("\n========== SIGNAL CHARACTERISTICS ==========")

    print(
        output[
            [
                "recording_id",
                "axis",
                "valid_samples",
                "mean",
                "std",
                "minimum",
                "maximum",
                "flat_pair_percentage",
                "abs_p99_sampled",
                "abs_p999_sampled",
            ]
        ].to_string(index=False)
    )

    print("\nReport saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
