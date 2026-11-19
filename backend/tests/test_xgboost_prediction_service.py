"""Automated tests for the NeuroScreen multiclass XGBoost inference service."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.services.xgboost_prediction_service import (
    xgboost_prediction_service,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads"

RAW_DATA_PATH = DATA_DIR / "X_raw.npy"
FEATURE_CSV_PATH = DATA_DIR / "ml_features" / "frequency_domain_features.csv"


@pytest.fixture(scope="module")
def service():
    """Load the trained XGBoost model once for this test module."""
    xgboost_prediction_service.load_model()

    assert xgboost_prediction_service.is_loaded is True

    return xgboost_prediction_service


@pytest.fixture
def valid_sensor_window():
    """Generate a finite, non-zero 512 x 6 sensor window."""
    rng = np.random.default_rng(42)

    return rng.normal(
        loc=0.0,
        scale=0.5,
        size=(512, 6),
    ).astype(np.float64)


def test_model_loads_successfully(service):
    assert service.is_loaded is True
    assert service.model is not None


def test_feature_schema_is_valid(service):
    assert len(service.feature_names) == 96
    assert len(set(service.feature_names)) == 96
    assert service.metadata["model_version"] == "1.0.0"


def test_valid_window_prediction(service, valid_sensor_window):
    result = service.predict(valid_sensor_window)

    assert 0 <= result["predicted_label"] <= 5
    assert result["predicted_condition"] in result["class_probabilities"]
    assert len(result["class_probabilities"]) == 6

    probabilities = np.array(
        list(result["class_probabilities"].values()),
        dtype=np.float64,
    )

    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)
    assert np.isclose(probabilities.sum(), 1.0, atol=1e-6)

    assert result["window_size"] == 512
    assert result["channels"] == 6
    assert result["feature_count"] == 96
    assert result["research_only"] is True
    assert result["probabilities_calibrated"] is False


@pytest.mark.parametrize(
    "invalid_window",
    [
        np.zeros((100, 6)),
        np.zeros((512, 5)),
        np.zeros((512, 6, 1)),
        np.zeros((6, 512)),
    ],
)
def test_invalid_input_shape_is_rejected(service, invalid_window):
    with pytest.raises((ValueError, TypeError)):
        service.predict(invalid_window)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_non_finite_sensor_values_are_rejected(service, invalid_value):
    window = np.ones((512, 6), dtype=np.float64)
    window[10, 2] = invalid_value

    with pytest.raises((ValueError, TypeError)):
        service.predict(window)


def test_zero_signal_is_rejected(service):
    zero_window = np.zeros((512, 6), dtype=np.float64)

    with pytest.raises((ValueError, TypeError)):
        service.predict(zero_window)


def test_training_and_inference_features_match(service):
    """Compare inference features against selected original PADS features."""

    if not RAW_DATA_PATH.is_file() or not FEATURE_CSV_PATH.is_file():
        pytest.skip("Original PADS raw windows or feature CSV are unavailable.")

    raw_windows = np.load(RAW_DATA_PATH, mmap_mode="r")
    feature_df = pd.read_csv(FEATURE_CSV_PATH)

    assert raw_windows.ndim == 3
    assert raw_windows.shape[1:] == (512, 6)
    assert "sample_index" in feature_df.columns

    indexed_features = feature_df.set_index("sample_index")

    sample_count = raw_windows.shape[0]
    sample_indices = np.linspace(
        0,
        sample_count - 1,
        num=min(3, sample_count),
        dtype=int,
    )

    for sample_index in sample_indices:
        assert sample_index in indexed_features.index

        extracted = service.extract_window_features(
            np.asarray(raw_windows[sample_index], dtype=np.float64)
        )

        actual = np.array(
            [extracted[name] for name in service.feature_names],
            dtype=np.float64,
        )

        expected = indexed_features.loc[
            sample_index,
            service.feature_names,
        ].to_numpy(dtype=np.float64)

        assert np.all(np.isfinite(actual))
        assert np.allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-8,
        ), f"Feature mismatch at PADS sample {sample_index}"

