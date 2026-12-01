
"""
Verify that backend XGBoost inference feature extraction
matches the original PADS training feature dataset.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.services.xgboost_prediction_service import (
    xgboost_prediction_service,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads"
RAW_DATA_PATH = DATA_DIR / "X_raw.npy"
FEATURE_CSV_PATH = (
    DATA_DIR / "ml_features" / "frequency_domain_features.csv"
)

RTOL = 1e-5
ATOL = 1e-8


def main() -> None:
    print("=" * 65)
    print("NEUROSCREEN XGBOOST FEATURE PARITY VERIFICATION")
    print("=" * 65)

    for path in (RAW_DATA_PATH, FEATURE_CSV_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {path}")

    print("\nLoading original raw windows...")
    raw_windows = np.load(RAW_DATA_PATH, mmap_mode="r")

    print("Loading original training features...")
    feature_df = pd.read_csv(FEATURE_CSV_PATH)

    if raw_windows.ndim != 3:
        raise ValueError(
            f"Expected 3D raw data, got shape {raw_windows.shape}"
        )

    if raw_windows.shape[1:] != (512, 6):
        raise ValueError(
            f"Unexpected raw window shape: {raw_windows.shape}"
        )

    if "sample_index" not in feature_df.columns:
        raise ValueError("Training CSV has no sample_index column.")

    if feature_df["sample_index"].duplicated().any():
        raise ValueError("Duplicate sample_index values found.")

    xgboost_prediction_service.load_model()

    feature_names = xgboost_prediction_service.feature_names

    missing = set(feature_names) - set(feature_df.columns)

    if missing:
        raise ValueError(
            f"Training CSV is missing features: {sorted(missing)}"
        )

    indexed_features = feature_df.set_index("sample_index")

    sample_count = len(raw_windows)

    # Check seven windows distributed across the dataset.
    sample_indices = np.linspace(
        0,
        sample_count - 1,
        num=min(7, sample_count),
        dtype=int,
    )

    print(f"\nRaw windows: {sample_count}")
    print(f"Training feature rows: {len(feature_df)}")
    print(f"Features per window: {len(feature_names)}")
    print(f"Sample indices: {sample_indices.tolist()}")

    overall_max_difference = 0.0

    for sample_index in sample_indices:

        if sample_index not in indexed_features.index:
            raise ValueError(
                f"Sample index {sample_index} is missing from CSV."
            )

        raw_window = np.asarray(
            raw_windows[sample_index],
            dtype=np.float64,
        )

        extracted = (
            xgboost_prediction_service.extract_window_features(
                raw_window
            )
        )

        actual = np.asarray(
            [extracted[name] for name in feature_names],
            dtype=np.float64,
        )

        expected = indexed_features.loc[
            sample_index,
            feature_names,
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(expected).all():
            raise ValueError(
                f"Training features contain NaN/Inf at {sample_index}."
            )

        differences = np.abs(actual - expected)
        max_difference = float(np.max(differences))

        overall_max_difference = max(
            overall_max_difference,
            max_difference,
        )

        matches = np.allclose(
            actual,
            expected,
            rtol=RTOL,
            atol=ATOL,
        )

        print(
            f"\nSample {sample_index}: "
            f"{'PASS' if matches else 'FAIL'}"
        )
        print(f"Maximum absolute difference: {max_difference:.12g}")

        if not matches:
            worst_index = int(np.argmax(differences))

            print("First diagnostic:")
            print("Feature:", feature_names[worst_index])
            print("Inference:", actual[worst_index])
            print("Training:", expected[worst_index])
            print("Difference:", differences[worst_index])

            raise AssertionError(
                f"Feature mismatch at sample {sample_index}."
            )

    print("\n" + "=" * 65)
    print("FEATURE PARITY VERIFICATION PASSED")
    print("All selected inference features match training features.")
    print("Maximum absolute difference:", overall_max_difference)
    print("=" * 65)


if __name__ == "__main__":
    main()
